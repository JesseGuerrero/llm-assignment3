"""QLoRA fine-tuning with Weave evaluations and radar charts.

Usage:
  Stage 1: python train.py --stage 1
  Stage 2: python train.py --stage 2
  Test:    python train.py --stage 1 --max-steps 30
"""
import json, os, math, argparse, asyncio, random
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import wandb
import weave
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from rouge_score import rouge_scorer

# ======================== CONFIG ========================
STAGES = {
    1: dict(base="checkpoints/stage_0", data="data/train.json",
            out="checkpoints/stage_1", epochs=10, lr=2e-4, batch=32, grad_accum=2),
    2: dict(base="checkpoints/stage_0", adapter="checkpoints/stage_1",
            data="data/stage2/train.json", out="checkpoints/stage_2",
            epochs=10, lr=1e-4, batch=16, grad_accum=2),
}
EARLY_STOP_PATIENCE = 3
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGETS = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
MAX_SEQ = 512
EVAL_N = 100
TRAIN_FRACTION = 0.25  # use quarter of the data, shuffled each run

JUDGE_URL = os.environ.get("JUDGE_URL", "http://localhost:8317/v1")
JUDGE_KEY = os.environ.get("JUDGE_KEY", "123")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-opus-4-6")

_model = None
_tokenizer = None
_current_loss = 2.0  # updated by LossTracker callback


# ======================== DATA ========================
def fmt_chat(s):
    user = f"{s['instruction']}\n\n{s['input']}" if s.get("input") else s["instruction"]
    return f"<|user|>\n{user}<|end|>\n<|assistant|>\n{s['output']}<|end|>"


def load_train(path, fraction=1.0):
    with open(path) as f:
        data = json.load(f)
    random.shuffle(data)
    n = int(len(data) * fraction)
    data = data[:n]
    return Dataset.from_list([{"text": fmt_chat(s)} for s in data])


def load_eval(path, n=None):
    with open(path) as f:
        data = json.load(f)
    return data[:n] if n else data


# ======================== GENERATION ========================
def generate_response(model, tokenizer, instruction, inp="", max_tokens=256):
    user = f"{instruction}\n\n{inp}" if inp else instruction
    prompt = f"<|user|>\n{user}<|end|>\n<|assistant|>\n"
    ids = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_tokens, temperature=0.1, do_sample=True)
    return tokenizer.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True)


# ======================== WEAVE MODEL ========================
class SFTCheckpoint(weave.Model):
    checkpoint_name: str

    @weave.op()
    async def predict(self, instruction: str, input: str = "",
                      output_ref: str = "", baseline_response: str = "",
                      eval_type: str = "") -> dict:
        resp = generate_response(_model, _tokenizer, instruction, input)
        return {"response": resp}


# ======================== WEAVE SCORERS (all 7 in one eval) ========================
@weave.op()
def rouge_l_scorer(output: dict, output_ref: str, eval_type: str) -> dict:
    if eval_type != "alpaca":
        return {"rouge_l": None}
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return {"rouge_l": sc.score(output_ref, output["response"])["rougeL"].fmeasure}


@weave.op()
def bertscore_scorer(output: dict, output_ref: str, eval_type: str) -> dict:
    if eval_type != "alpaca":
        return {"bertscore": None}
    from bert_score import score as bs
    _, _, F = bs([output["response"]], [output_ref], lang="en", verbose=False, device="cuda")
    return {"bertscore": F[0].item()}


@weave.op()
def judge_scorer(output: dict, instruction: str, baseline_response: str, eval_type: str) -> dict:
    if eval_type != "alpaca":
        return {"judge_win": None}
    try:
        from openai import OpenAI
        client = OpenAI(base_url=JUDGE_URL, api_key=JUDGE_KEY)
        resp = client.chat.completions.create(
            model=JUDGE_MODEL, max_tokens=5, temperature=0,
            messages=[{"role": "user", "content":
                f'Compare responses to: "{instruction[:200]}"\n'
                f'A (baseline): {baseline_response[:300]}\n'
                f'B (current): {output["response"][:300]}\n'
                f'Which is better? Reply ONLY "A", "B", or "TIE".'}])
        ans = resp.choices[0].message.content.strip().upper()
        win = 1.0 if "B" in ans else (0.5 if "TIE" in ans else 0.0)
        return {"judge_win": win}
    except Exception:
        return {"judge_win": 0.0}


@weave.op()
def json_validity_scorer(output: dict, eval_type: str) -> dict:
    if eval_type != "json":
        return {"json_valid": None}
    try:
        json.loads(output["response"])
        return {"json_valid": True}
    except Exception:
        return {"json_valid": False}


@weave.op()
def schema_compliance_scorer(output: dict, output_ref: str, eval_type: str) -> dict:
    if eval_type != "json":
        return {"schema_ok": None}
    try:
        parsed = json.loads(output["response"])
        ref = json.loads(output_ref)
        if isinstance(ref, dict) and isinstance(parsed, dict):
            ok = set(ref.keys()) == set(parsed.keys())
        else:
            ok = type(parsed) == type(ref)
        return {"schema_ok": ok}
    except Exception:
        return {"schema_ok": False}


@weave.op()
def exact_match_scorer(output: dict, output_ref: str, eval_type: str) -> dict:
    if eval_type != "json":
        return {"exact_match": None}
    try:
        parsed = json.loads(output["response"])
        ref = json.loads(output_ref)
        return {"exact_match": json.dumps(parsed, sort_keys=True) == json.dumps(ref, sort_keys=True)}
    except Exception:
        return {"exact_match": False}


@weave.op()
def loss_scorer(output: dict) -> dict:
    return {"norm_loss": max(0.0, 1.0 - _current_loss / 2.0)}


# ======================== RADAR CHART ========================
def make_radar(metrics, title=""):
    labels = list(metrics.keys())
    vals = list(metrics.values()) + [list(metrics.values())[0]]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist() + [0]
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.fill(angles, vals, color="#e74c3c", alpha=0.25)
    ax.plot(angles, vals, color="#e74c3c", linewidth=2, marker="o", markersize=5)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=9)
    ax.set_ylim(0, 1)
    ax.set_title(title, size=13, y=1.1)
    plt.tight_layout()
    return fig


# ======================== LOSS TRACKER ========================
class LossTracker(TrainerCallback):
    """Keeps _current_loss updated for the loss scorer."""
    def on_log(self, args, state, control, logs=None, **kwargs):
        global _current_loss
        if logs and "loss" in logs:
            _current_loss = logs["loss"]


# ======================== EVAL CALLBACK ========================
class EvalCallback(TrainerCallback):
    def __init__(self, a_eval, j_eval, baselines_a, half_epoch_steps, stage, out_dir):
        self.a_eval = a_eval
        self.j_eval = j_eval
        self.base_a = baselines_a
        self.half = half_epoch_steps
        self.stage = stage
        self.out_dir = out_dir

        # Early stopping state (maximize combined score)
        self.best_score = 0.0
        self.best_epoch = 0
        self.epochs_without_improvement = 0
        self.last_eval_epoch = -1

        # Build ONE combined Weave dataset (alpaca + json rows)
        rows = []
        for s, b in zip(a_eval, baselines_a):
            rows.append({
                "instruction": s["instruction"], "input": s.get("input", ""),
                "output_ref": s["output"], "baseline_response": b,
                "eval_type": "alpaca",
            })
        for s in j_eval:
            rows.append({
                "instruction": s["instruction"], "input": s.get("input", ""),
                "output_ref": s["output"], "baseline_response": "",
                "eval_type": "json",
            })
        self.dataset = weave.Dataset(name="combined_eval", rows=rows)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step > 0 and state.global_step % self.half == 0:
            self._run_eval(state, control)

    def _run_eval(self, state, control):
        global _current_loss
        epoch = state.global_step / (self.half * 2)
        name = f"stage{self.stage}_epoch{epoch:.1f}"
        print(f"\n--- Weave Eval: {name} ---")
        _model.eval()

        # Update loss from training state
        _current_loss = next((h["loss"] for h in reversed(state.log_history) if "loss" in h), 2.0)

        # Single evaluation with all 7 scorers
        checkpoint = SFTCheckpoint(checkpoint_name=name)
        evaluation = weave.Evaluation(
            name=f"eval_{name}",
            dataset=self.dataset,
            scorers=[rouge_l_scorer, bertscore_scorer, judge_scorer,
                     json_validity_scorer, schema_compliance_scorer,
                     exact_match_scorer, loss_scorer],
        )
        results = asyncio.run(evaluation.evaluate(checkpoint))

        # Extract summary metrics
        n_a = len(self.a_eval)
        n_j = len(self.j_eval)
        rouge_l = results.get("rouge_l_scorer", {}).get("rouge_l", {}).get("mean", 0)
        bertscore = results.get("bertscore_scorer", {}).get("bertscore", {}).get("mean", 0)
        judge_wr = results.get("judge_scorer", {}).get("judge_win", {}).get("mean", 0)
        jv = results.get("json_validity_scorer", {}).get("json_valid", {})
        sc = results.get("schema_compliance_scorer", {}).get("schema_ok", {})
        em = results.get("exact_match_scorer", {}).get("exact_match", {})
        json_valid = jv.get("true_count", 0) / max(n_j, 1) if isinstance(jv, dict) else 0
        schema_ok = sc.get("true_count", 0) / max(n_j, 1) if isinstance(sc, dict) else 0
        exact = em.get("true_count", 0) / max(n_j, 1) if isinstance(em, dict) else 0
        norm_loss = max(0.0, 1.0 - _current_loss / 2.0)

        metrics = {
            "Judge Win Rate": judge_wr,
            "BERTScore": bertscore,
            "ROUGE-L": rouge_l,
            "JSON Validity": json_valid,
            "Schema Compliance": schema_ok,
            "Exact Match": exact,
            "1-NormLoss": norm_loss,
        }

        # Combined score = average of all 7 metrics (all 0-1 scale)
        combined = np.mean(list(metrics.values()))
        metrics["Combined"] = combined

        # Log scalars to wandb
        wandb.log({f"eval/{k}": v for k, v in metrics.items()}, step=state.global_step)

        # Radar chart (exclude Combined from radar, it's the average)
        radar_metrics = {k: v for k, v in metrics.items() if k != "Combined"}
        fig = make_radar(radar_metrics, title=f"Epoch {epoch:.1f} (combined={combined:.3f})")
        wandb.log({"eval/radar": wandb.Image(fig)}, step=state.global_step)
        plt.close(fig)

        print(" | ".join(f"{k}: {v:.3f}" for k, v in metrics.items()))

        # Early stopping: check once per full epoch, optimize combined score
        current_epoch = int(epoch)
        if current_epoch > self.last_eval_epoch:
            self.last_eval_epoch = current_epoch
            if combined > self.best_score:
                self.best_score = combined
                self.best_epoch = current_epoch
                self.epochs_without_improvement = 0
                best_dir = os.path.join(self.out_dir, "best")
                os.makedirs(best_dir, exist_ok=True)
                _model.save_pretrained(best_dir)
                _tokenizer.save_pretrained(best_dir)
                print(f"  ** New best model saved (combined={combined:.4f}, epoch={current_epoch}) **")
            else:
                self.epochs_without_improvement += 1
                print(f"  No improvement for {self.epochs_without_improvement}/{EARLY_STOP_PATIENCE} epochs "
                      f"(best={self.best_score:.4f} @ epoch {self.best_epoch})")
                if self.epochs_without_improvement >= EARLY_STOP_PATIENCE:
                    print(f"  *** EARLY STOPPING at epoch {current_epoch} ***")
                    control.should_training_stop = True

        _model.train()


# ======================== MAIN ========================
def main():
    global _model, _tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    cfg = STAGES[args.stage]
    epochs = args.epochs or cfg["epochs"]

    # Init tracking
    wandb.init(project="phi35-sft", name=f"stage{args.stage}", config={
        "stage": args.stage, "epochs": epochs, "lr": cfg["lr"],
        "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "max_seq": MAX_SEQ,
    })
    try:
        weave.init(f"phi35-sft")
    except Exception as e:
        print(f"[WARN] Weave init failed: {e}")

    print(f"=== Stage {args.stage} QLoRA ===")

    # Load tokenizer + model in 4-bit
    _tokenizer = AutoTokenizer.from_pretrained(cfg["base"])
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    _model = AutoModelForCausalLM.from_pretrained(
        cfg["base"], quantization_config=bnb, device_map="auto", attn_implementation="eager",
    )

    # For stage 2, load stage 1 adapter first
    if args.stage == 2 and "adapter" in cfg:
        from peft import PeftModel
        _model = PeftModel.from_pretrained(_model, cfg["adapter"])
        _model = _model.merge_and_unload()

    _model = prepare_model_for_kbit_training(_model)
    _model = get_peft_model(_model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM",
    ))
    _model.print_trainable_parameters()

    # Load eval data
    a_eval = load_eval("data/eval.json", EVAL_N)
    j_eval = load_eval("data/stage2/eval.json")
    train_data = load_train(cfg["data"], TRAIN_FRACTION)
    print(f"Train: {len(train_data)} (shuffled {TRAIN_FRACTION*100:.0f}% of full set), "
          f"Alpaca eval: {len(a_eval)}, JSON eval: {len(j_eval)}")

    # Load pre-generated baseline responses (checkpoint 0, static files)
    with open("data/baselines_alpaca.json") as f:
        base_a = json.load(f)[:EVAL_N]

    # Compute half-epoch steps
    eff_batch = cfg["batch"] * cfg["grad_accum"]
    steps_per_epoch = math.ceil(len(train_data) / eff_batch)
    half = max(1, steps_per_epoch // 2)
    print(f"Steps/epoch: {steps_per_epoch}, eval every {half} steps")

    # Train
    trainer = SFTTrainer(
        model=_model,
        args=SFTConfig(
            output_dir=cfg["out"], num_train_epochs=epochs, max_steps=args.max_steps,
            per_device_train_batch_size=cfg["batch"],
            gradient_accumulation_steps=cfg["grad_accum"],
            learning_rate=cfg["lr"], lr_scheduler_type="cosine",
            warmup_ratio=0.05, weight_decay=0.01, bf16=True,
            logging_steps=10, save_strategy="epoch",
            max_length=MAX_SEQ, dataset_text_field="text", report_to="wandb",
        ),
        train_dataset=train_data,
        processing_class=_tokenizer,
        callbacks=[
            LossTracker(),
            eval_cb := EvalCallback(a_eval, j_eval, base_a, half, args.stage, cfg["out"]),
        ],
    )
    trainer.train()

    # Copy best model to final checkpoint dir
    best_dir = os.path.join(cfg["out"], "best")
    if os.path.exists(best_dir):
        import shutil
        for f in os.listdir(best_dir):
            shutil.copy2(os.path.join(best_dir, f), cfg["out"])
        print(f"\nBest adapter (epoch {eval_cb.best_epoch}, combined={eval_cb.best_score:.4f}) saved to {cfg['out']}")
    else:
        _model.save_pretrained(cfg["out"])
        _tokenizer.save_pretrained(cfg["out"])
        print(f"\nFinal adapter saved to {cfg['out']}")
    wandb.finish()


if __name__ == "__main__":
    main()
