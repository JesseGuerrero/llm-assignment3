"""Run baseline (checkpoint 0) evaluation on Weave with all 7 scorers."""
import json, asyncio, os
import torch
import weave
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from rouge_score import rouge_scorer

JUDGE_URL = os.environ.get("JUDGE_URL", "http://localhost:8317/v1")
JUDGE_KEY = os.environ.get("JUDGE_KEY", "123")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-opus-4-6")

# Load baseline responses (pre-generated, no GPU needed for these)
with open("data/baselines_alpaca.json") as f:
    base_alpaca = json.load(f)[:100]
with open("data/baselines_json.json") as f:
    base_json = json.load(f)

# Build combined dataset
with open("data/eval.json") as f:
    a_eval = json.load(f)[:100]
with open("data/stage2/eval.json") as f:
    j_eval = json.load(f)

rows = []
for s, b in zip(a_eval, base_alpaca):
    rows.append({
        "instruction": s["instruction"], "input": s.get("input", ""),
        "output_ref": s["output"], "baseline_response": b,
        "eval_type": "alpaca",
    })
for s, b in zip(j_eval, base_json):
    rows.append({
        "instruction": s["instruction"], "input": s.get("input", ""),
        "output_ref": s["output"], "baseline_response": "",
        "eval_type": "json",
    })

# Weave model that returns pre-generated baseline responses
_responses = {}
for i, (s, b) in enumerate(zip(a_eval, base_alpaca)):
    _responses[s["instruction"]] = b
for i, (s, b) in enumerate(zip(j_eval, base_json)):
    _responses[s["instruction"]] = b


class BaselineModel(weave.Model):
    checkpoint_name: str = "baseline_checkpoint0"

    @weave.op()
    async def predict(self, instruction: str, input: str = "",
                      output_ref: str = "", baseline_response: str = "",
                      eval_type: str = "") -> dict:
        return {"response": _responses.get(instruction, "")}


# Same scorers as train.py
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
    # Baseline vs itself = tie
    return {"judge_win": 0.5}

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
    # Baseline has no training loss — use a high default
    return {"norm_loss": 0.0}


if __name__ == "__main__":
    weave.init("phi35-sft")
    print(f"Evaluating baseline: {len(rows)} samples (100 alpaca + {len(j_eval)} json)")

    dataset = weave.Dataset(name="combined_eval", rows=rows)
    model = BaselineModel()

    evaluation = weave.Evaluation(
        name="eval_baseline_checkpoint0",
        dataset=dataset,
        scorers=[rouge_l_scorer, bertscore_scorer, judge_scorer,
                 json_validity_scorer, schema_compliance_scorer,
                 exact_match_scorer, loss_scorer],
    )
    results = asyncio.run(evaluation.evaluate(model))
    print("\n=== Baseline Results ===")
    print(json.dumps(results, indent=2, default=str))
