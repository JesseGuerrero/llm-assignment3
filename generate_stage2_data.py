"""Phase 1b: Generate Stage 2 JSON Instruct dataset via teacher model (imitation learning).

Sends structured-output prompts to a teacher LLM, validates JSON responses,
and saves as (instruction, input, output) training examples.
"""
import json
import os
import time
import re
import random
import argparse
from openai import OpenAI

LLM_API_URL = os.environ.get("LLM_API_URL", "http://23.171.9.3:8317/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "123")
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-opus-4-6")

PROMPTS_PATH = "prompts.json"
OUTPUT_DIR = "data/stage2"
TRAIN_PATH = os.path.join(OUTPUT_DIR, "train.json")
EVAL_PATH = os.path.join(OUTPUT_DIR, "eval.json")
RAW_PATH = os.path.join(OUTPUT_DIR, "raw_responses.json")
REPORT_PATH = os.path.join(OUTPUT_DIR, "generation_report.json")

EVAL_RATIO = 0.1
SEED = 42
MAX_RETRIES = 2

SYSTEM_PROMPT = (
    "You are a precise data-generation assistant. "
    "Always respond with ONLY valid JSON — no markdown fences, no explanation, no extra text. "
    "Just the raw JSON object or array."
)


def get_client():
    return OpenAI(base_url=LLM_API_URL, api_key=LLM_API_KEY)


def call_teacher(client, instruction, input_text, retries=MAX_RETRIES):
    """Call teacher model and return raw response text."""
    user_msg = instruction
    if input_text:
        user_msg += f"\n\nInput:\n{input_text}"

    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=1024,
                temperature=0.3,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"  API error (attempt {attempt+1}): {e}")
            if attempt < retries:
                time.sleep(2 ** attempt)
    return None


def extract_json(text):
    """Try to extract JSON from response, handling markdown fences."""
    # Strip markdown code fences if present
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
        text = text.strip()
    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        return None


def generate_all(client, prompts):
    """Generate teacher responses for all prompts across all task types."""
    results = []
    stats = {"total": 0, "valid": 0, "invalid": 0, "api_fail": 0}

    for task_type, task_prompts in prompts.items():
        print(f"\n=== {task_type} ({len(task_prompts)} prompts) ===")
        for i, prompt in enumerate(task_prompts):
            stats["total"] += 1
            instruction = prompt["instruction"]
            input_text = prompt.get("input", "")

            print(f"  [{i+1}/{len(task_prompts)}] {instruction[:60]}...")
            raw = call_teacher(client, instruction, input_text)

            if raw is None:
                print(f"    FAIL: API returned no response")
                stats["api_fail"] += 1
                continue

            valid_json = extract_json(raw)
            if valid_json is None:
                # Retry once with stronger prompt
                print(f"    Invalid JSON, retrying with stricter prompt...")
                retry_instruction = (
                    instruction + "\n\nIMPORTANT: Return ONLY raw valid JSON. "
                    "No markdown, no explanation."
                )
                raw = call_teacher(client, retry_instruction, input_text, retries=1)
                if raw:
                    valid_json = extract_json(raw)

            if valid_json is None:
                print(f"    FAIL: Could not get valid JSON")
                stats["invalid"] += 1
                continue

            stats["valid"] += 1
            results.append({
                "task_type": task_type,
                "instruction": instruction,
                "input": input_text,
                "output": valid_json,
                "raw_response": raw,
            })

    return results, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Test with 1 prompt per type")
    args = parser.parse_args()

    with open(PROMPTS_PATH) as f:
        prompts = json.load(f)

    if args.dry_run:
        prompts = {k: v[:1] for k, v in prompts.items()}
        print("DRY RUN: 1 prompt per task type")

    total_prompts = sum(len(v) for v in prompts.values())
    print(f"Loaded {total_prompts} prompts across {len(prompts)} task types")

    client = get_client()
    results, stats = generate_all(client, prompts)

    # Save raw responses
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(RAW_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Stratified train/eval split: hold out EVAL_PER_TYPE samples per task type
    EVAL_PER_TYPE = 2
    by_type = {}
    for r in results:
        by_type.setdefault(r["task_type"], []).append(r)

    random.seed(SEED)
    train_data, eval_data = [], []
    for task_type, samples in sorted(by_type.items()):
        random.shuffle(samples)
        for s in samples[:EVAL_PER_TYPE]:
            eval_data.append({"instruction": s["instruction"], "input": s["input"], "output": s["output"]})
        for s in samples[EVAL_PER_TYPE:]:
            train_data.append({"instruction": s["instruction"], "input": s["input"], "output": s["output"]})

    with open(TRAIN_PATH, "w") as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    with open(EVAL_PATH, "w") as f:
        json.dump(eval_data, f, indent=2, ensure_ascii=False)

    # Save report
    report = {
        "teacher_model": LLM_MODEL,
        "api_url": LLM_API_URL,
        "stats": stats,
        "task_type_counts": {
            t: sum(1 for r in results if r["task_type"] == t)
            for t in prompts.keys()
        },
        "train_count": len(train_data),
        "eval_count": len(eval_data),
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== Done ===")
    print(f"Total: {stats['total']}, Valid: {stats['valid']}, "
          f"Invalid: {stats['invalid']}, API fail: {stats['api_fail']}")
    print(f"Train: {len(train_data)}, Eval: {len(eval_data)}")


if __name__ == "__main__":
    main()
