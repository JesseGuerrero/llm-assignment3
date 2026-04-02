"""Phase 1a: Alpaca Data Preparation.

Loads alpaca-cleaned, validates/cleans samples, and splits into train + held-out eval.
"""
import json
import random
import re
import os

RAW_PATH = "data/raw/alpaca_data_cleaned.json"
TRAIN_PATH = "data/train.json"
EVAL_PATH = "data/eval.json"
REPORT_PATH = "data/validation_report.json"
EVAL_RATIO = 0.05
SEED = 42


def load_raw(path):
    with open(path) as f:
        return json.load(f)


def normalize_text(text):
    """Normalize whitespace: tabs to spaces, strip CR, collapse blank lines."""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = text.replace('\t', '    ')
    while '\n\n\n' in text:
        text = text.replace('\n\n\n', '\n\n')
    return text.strip()


def validate_sample(sample):
    """Return (True, None) if valid, or (False, reason) if rejected."""
    # Schema: must have exactly the three keys
    if set(sample.keys()) != {"instruction", "input", "output"}:
        return False, "wrong_keys"
    for key in ("instruction", "input", "output"):
        if not isinstance(sample[key], str):
            return False, f"non_string_{key}"
    instr = sample["instruction"].strip()
    output = sample["output"].strip()
    inp = sample["input"].strip()

    # Instruction and output must be non-empty
    if not instr:
        return False, "empty_instruction"
    if not output:
        return False, "empty_output"
    # Instruction too short to be meaningful
    if len(instr.split()) < 2:
        return False, "instruction_too_short"
    # Output too short AND not a plausible classification answer
    if len(output.split()) < 2 and len(output) < 5:
        return False, "output_too_short"
    # Total length too large (noise)
    if len(instr) + len(inp) + len(output) > 10000:
        return False, "too_long"
    # Instruction is just a copy of the output
    if instr.lower() == output.lower():
        return False, "copy_paste"
    # Unfilled placeholder: literal "[insert ..."
    if re.search(r'\[insert\s', output, re.I):
        return False, "placeholder_in_output"
    # TODO/FIXME markers
    if re.search(r'\bTODO\b|\bFIXME\b', output):
        return False, "placeholder_in_output"
    # Output with 3+ bracketed placeholders like [Name], [Company]
    brackets = re.findall(r'\[[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\]', output)
    if len(brackets) >= 3:
        return False, "too_many_placeholders"
    # Control characters
    if re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', instr + inp + output):
        return False, "control_chars"
    # URL-heavy output (>5 URLs suggests scraped content)
    if output.count('http') > 5:
        return False, "url_heavy"
    return True, None


def normalize(sample):
    return {
        "instruction": normalize_text(sample["instruction"]),
        "input": normalize_text(sample["input"]),
        "output": normalize_text(sample["output"]),
    }


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    raw = load_raw(RAW_PATH)
    print(f"Raw samples: {len(raw)}")

    # Validate and normalize
    clean = []
    rejected = {}
    for s in raw:
        ok, reason = validate_sample(s)
        if ok:
            clean.append(normalize(s))
        else:
            rejected[reason] = rejected.get(reason, 0) + 1

    total_rejected = sum(rejected.values())
    print(f"Rejected {total_rejected} samples:")
    for reason, count in sorted(rejected.items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count}")
    print(f"Clean samples: {len(clean)}")

    # Deduplicate by instruction text
    seen = set()
    deduped = []
    for s in clean:
        key = s["instruction"].lower()
        if key not in seen:
            seen.add(key)
            deduped.append(s)
    dup_count = len(clean) - len(deduped)
    print(f"Removed {dup_count} duplicates")
    clean = deduped

    # Split into train and held-out eval
    random.seed(SEED)
    random.shuffle(clean)
    eval_size = int(len(clean) * EVAL_RATIO)
    eval_data = clean[:eval_size]
    train_data = clean[eval_size:]

    # Save splits
    save_json(train_data, TRAIN_PATH)
    save_json(eval_data, EVAL_PATH)
    print(f"Train: {len(train_data)}, Eval (held-out): {len(eval_data)}")

    # Save validation report
    report = {
        "raw_count": len(raw),
        "rejected": rejected,
        "rejected_total": total_rejected,
        "duplicates_removed": dup_count,
        "clean_total": len(clean),
        "train_count": len(train_data),
        "eval_count": len(eval_data),
        "eval_ratio": EVAL_RATIO,
        "seed": SEED,
    }
    save_json(report, REPORT_PATH)
    print(f"Validation report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
