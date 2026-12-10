"""Interactive natural-language terminal chat CLI for hopper_v0 predictions."""

from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hopper_v0_best.joblib"
LABELS = ["A", "B", "C", "D"]

BASELINES = {
    "t": {
        "stem": 84,
        "base_len": 20,
        "digits": 0,
        "long": 42,
        "very_long": 60,
        "short": 10,
        "very_short": 6,
    },
    "c": {
        "stem": 117,
        "base_len": 6,
        "digits": 2,
        "long": 10,
        "very_long": 14,
        "short": 4,
        "very_short": 2,
    },
}

OPTION_SUBJECT_PATTERN = re.compile(
    r"\b(?:option|opt)\s+([a-dA-D])\b"
    r"|\b([A-D])\b"
    r"|\b([a-d])\b(?=\s+(?:is|was|has|looks|seems)\b|\s*[=:])"
)
FOUR_LENGTHS_PATTERN = re.compile(
    r"\b(?:lengths?|options?|opts?)\s*[:=]?\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)[\s,]+(\d+)\b",
    re.IGNORECASE,
)
PER_OPTION_LEN_PATTERN = re.compile(
    r"(?:\b(?:option|opt)\s+([a-dA-D])|\b([a-dA-D]))\s*(?:=|is|:)\s*(\d+)\b",
    re.IGNORECASE,
)
STEM_PATTERN = re.compile(
    r"\b(?:stem|question|q)\s*(?:len|length)?\s*[:=]?\s*(\d+)\b"
    r"|\b(\d+)\s*(?:char|chars|character|characters)\s+stem\b",
    re.IGNORECASE,
)
TIED_PATTERN = re.compile(
    r"\b(?:all\s+)?(?:options?\s+)?(?:tied|equal|same(?:\s+length)?)(?:\s*(?:at|@|=|:)\s*(\d+))?\b",
    re.IGNORECASE,
)
PREDICATE_FIRST_PATTERN = re.compile(
    r"\b(longest|shortest)(?:\s+(?:option|opt|choice|one))?\s*(?:is|:|=)\s*(?:option\s+|opt\s+)?([a-dA-D])\b",
    re.IGNORECASE,
)


def load_model_bundle(model_path: Path = MODEL_PATH) -> dict:
    """Load the saved joblib model bundle."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    return joblib.load(model_path)


def _detect_question_type(text: str) -> str:
    """Detect 'c' (calculation) vs 't' (theory); defaults to 't'."""
    if re.search(r"\b(?:calc|calculation|calculations|math|numerical|numeric)\b", text, re.I):
        return "c"
    if re.search(r"\b(?:theory|theoretical|conceptual|concept)\b", text, re.I):
        return "t"
    if re.search(r"^\s*c\s*[,:]|\btype\s*[:=]?\s*c\b", text, re.I):
        return "c"
    if re.search(r"^\s*t\s*[,:]|\btype\s*[:=]?\s*t\b", text, re.I):
        return "t"
    return "t"


def _apply_structural_cues(segment: str, targets: list[str], state: dict) -> None:
    """Apply decimal, minus, punctuation, and digit cues to target option letters."""
    if re.search(r"\b(?:no|without)\s+decimals?\b", segment, re.I):
        for letter in targets:
            state["has_decimal"][letter] = 0
    elif re.search(r"\b(?:decimal|decimals|decimal point|float)\b", segment, re.I):
        for letter in targets:
            state["has_decimal"][letter] = 1
            state["digits"][letter] = max(state["digits"][letter], 2)

    if re.search(r"\b(?:no\s+minus|non-negative)\b", segment, re.I):
        for letter in targets:
            state["has_minus"][letter] = 0
    elif re.search(r"\b(?:minus|negative|neg)\b", segment, re.I):
        for letter in targets:
            state["has_minus"][letter] = 1

    if re.search(r"\b(?:commas|parentheses|parens|punct|punctuation)\b", segment, re.I):
        for letter in targets:
            state["punct"][letter] = max(state["punct"][letter], 2)
    elif re.search(r"\b(?:comma|parenthesis|semicolon|colon)\b", segment, re.I):
        for letter in targets:
            state["punct"][letter] = max(state["punct"][letter], 1)

    digit_count = re.search(r"\b(\d+)\s+digits?\b", segment, re.I)
    if re.search(r"\bno\s+digits?\b", segment, re.I):
        for letter in targets:
            state["digits"][letter] = 0
    elif digit_count:
        val = int(digit_count.group(1))
        for letter in targets:
            state["digits"][letter] = val
    elif re.search(r"\b(?:has\s+digits?|digits?|numbers?)\b", segment, re.I):
        for letter in targets:
            state["digits"][letter] = max(state["digits"][letter], 2)


def _apply_relative_length(segment: str, target: str, lens: dict[str, int], base: dict) -> None:
    """Apply qualitative length cues (longer/longest/shorter/shortest) to one option."""
    if re.search(r"\b(?:much|way|far)\s+(?:the\s+)?(?:longer|longest)\b|\bvery\s+long\b", segment, re.I):
        lens[target] = max(lens[target], base["very_long"])
    elif re.search(r"\b(?:longer|longest|long)\b", segment, re.I):
        lens[target] = max(lens[target], base["long"])

    if re.search(r"\b(?:much|way|far)\s+(?:the\s+)?(?:shorter|shortest)\b|\bvery\s+short\b", segment, re.I):
        lens[target] = min(lens[target], base["very_short"])
    elif re.search(r"\b(?:shorter|shortest|short)\b", segment, re.I):
        lens[target] = min(lens[target], base["short"])


def parse_prompt(text: str) -> dict:
    """Parse a natural-language structural prompt into raw feature values."""
    qtype = _detect_question_type(text)
    base = BASELINES[qtype]

    stem_match = STEM_PATTERN.search(text)
    stem_len = int(stem_match.group(1) or stem_match.group(2)) if stem_match else base["stem"]

    lens = {letter: base["base_len"] for letter in LABELS}
    explicit_lens_locked = False

    tied_match = TIED_PATTERN.search(text)
    if tied_match:
        tied_val = int(tied_match.group(1)) if tied_match.group(1) else base["base_len"]
        lens = {letter: tied_val for letter in LABELS}
        explicit_lens_locked = True

    four_match = FOUR_LENGTHS_PATTERN.search(text)
    if four_match:
        for idx, letter in enumerate(LABELS):
            lens[letter] = int(four_match.group(idx + 1))
        explicit_lens_locked = True

    for m in PER_OPTION_LEN_PATTERN.finditer(text):
        letter = (m.group(1) or m.group(2)).upper()
        lens[letter] = int(m.group(3))

    state = {
        "digits": {letter: base["digits"] for letter in LABELS},
        "has_decimal": {letter: 0 for letter in LABELS},
        "has_minus": {letter: 0 for letter in LABELS},
        "punct": {letter: 0 for letter in LABELS},
    }

    if not explicit_lens_locked:
        for m in PREDICATE_FIRST_PATTERN.finditer(text):
            kind, letter = m.group(1).lower(), m.group(2).upper()
            if kind == "longest":
                lens[letter] = max(lens[letter], base["long"])
            else:
                lens[letter] = min(lens[letter], base["short"])

    for clause in re.split(r"[,;]", text):
        subjects = [
            (m.start(), m.end(), (m.group(1) or m.group(2) or m.group(3)).upper())
            for m in OPTION_SUBJECT_PATTERN.finditer(clause)
        ]
        if not subjects:
            _apply_structural_cues(clause, LABELS, state)
            continue

        for idx, (start, _, letter) in enumerate(subjects):
            end = subjects[idx + 1][0] if idx + 1 < len(subjects) else len(clause)
            span = clause[start:end]
            _apply_structural_cues(span, [letter], state)
            if not explicit_lens_locked:
                _apply_relative_length(span, letter, lens, base)

    return {
        "question_length": stem_len,
        "question_type": qtype,
        "lens": lens,
        "digits": state["digits"],
        "has_decimal": state["has_decimal"],
        "has_minus": state["has_minus"],
        "punct": state["punct"],
    }


def _unique_extreme(values: list[int], find_max: bool) -> str:
    """Return 'A'..'D' if there is a strict unique max/min value, else 'TIE'."""
    target = max(values) if find_max else min(values)
    winners = [LABELS[idx] for idx, val in enumerate(values) if val == target]
    return winners[0] if len(winners) == 1 else "TIE"


def build_feature_row(raw: dict) -> pd.DataFrame:
    """Engineer V2 + V4 features from parsed prompt values as a single-row DataFrame."""
    opt_vals = [raw["lens"][letter] for letter in LABELS]
    arr = np.array(opt_vals, dtype=float)
    row_mean = float(arr.mean())
    row_std = float(arr.std(ddof=0))

    row: dict[str, object] = {
        "question_length": raw["question_length"],
        "question_type": raw["question_type"],
        "mean_opt_len": row_mean,
        "len_spread": int(arr.max() - arr.min()),
        "longest_opt": _unique_extreme(opt_vals, find_max=True),
        "shortest_opt": _unique_extreme(opt_vals, find_max=False),
    }

    dec_sum = sum(raw["has_decimal"][letter] for letter in LABELS)
    for idx, letter in enumerate(LABELS):
        val = opt_vals[idx]
        has_dec = raw["has_decimal"][letter]
        row[f"len_{letter}"] = val
        row[f"len_ratio_{letter}"] = (val / row_mean) if row_mean > 0 else 0.0
        row[f"len_z_{letter}"] = (val - row_mean) / (row_std + 1e-5)
        row[f"digits_{letter}"] = raw["digits"][letter]
        row[f"has_decimal_{letter}"] = has_dec
        row[f"has_minus_{letter}"] = raw["has_minus"][letter]
        row[f"punct_{letter}"] = raw["punct"][letter]
        row[f"is_unique_precision_{letter}"] = (
            1 if ((has_dec == 1 and dec_sum == 1) or (has_dec == 0 and dec_sum == 3)) else 0
        )

    return pd.DataFrame([row])


def format_interpreted_summary(df_row: pd.DataFrame) -> str:
    """Build a concise 1-line summary of the interpreted feature values."""
    r = df_row.iloc[0]
    lens_str = "/".join(str(int(r[f"len_{l}"])) for l in LABELS)
    telltales = []
    for l in LABELS:
        flags = []
        if r[f"has_decimal_{l}"]:
            flags.append("dec")
        if r[f"has_minus_{l}"]:
            flags.append("neg")
        if r[f"punct_{l}"] > 0:
            flags.append(f"punct={int(r[f'punct_{l}'])}")
        if flags:
            telltales.append(f"{l}({','.join(flags)})")
    extra = f" | cues=[{', '.join(telltales)}]" if telltales else ""
    return (
        f"Interpreted: type={r['question_type']}, stem={int(r['question_length'])}, "
        f"lens(A/B/C/D)={lens_str}, longest={r['longest_opt']}, shortest={r['shortest_opt']}{extra}"
    )


def print_help() -> None:
    """Print example natural-language prompts for the chat CLI."""
    print("Example prompts:")
    print("  1. theory, C is much longer than the others")
    print("  2. calc, lengths 5 5 5 5")
    print("  3. theory, A is longest")
    print("  4. stem 120, lengths 40 45 95 42")
    print("Commands: 'help' for examples, 'exit' or 'quit' to stop.\n")


def run_chat(bundle: dict) -> None:
    """Run the interactive terminal prediction loop."""
    pipeline = bundle["pipeline"]
    int_to_label = bundle["int_to_label"]
    feature_cols = bundle["num_features"] + bundle["cat_features"]
    policy = bundle.get("inference_policy", "standard")

    print(
        f"hopper_v0 Interactive Predictor | Loaded {bundle['tier']} "
        f"({bundle['model_name']}, policy={policy}) from {MODEL_PATH.name}"
    )
    print("Type a question description, 'help' for examples, or 'exit'/'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        cmd = user_input.lower()
        if cmd in {"exit", "quit"}:
            print("Goodbye.")
            break
        if cmd == "help":
            print_help()
            continue

        raw = parse_prompt(user_input)
        df_row = build_feature_row(raw)
        probs = pipeline.predict_proba(df_row[feature_cols])[0]

        policy_note = ""
        if policy == "hybrid_bc_for_calc" and df_row.iloc[0]["question_type"] == "c":
            pred_idx = 1 if probs[1] >= probs[2] else 2
            policy_note = "  [Hybrid calc rule: A/D masked -> B vs C]"
        else:
            pred_idx = int(np.argmax(probs))
        pred_label = int_to_label[pred_idx]

        prob_str = ", ".join(
            f"{int_to_label[idx]}: {probs[idx] * 100:.1f}%" for idx in range(len(LABELS))
        )
        print(f"  {format_interpreted_summary(df_row)}")
        print(f"  Prediction: {pred_label}  ({prob_str}){policy_note}\n")


def main() -> None:
    """Load the model bundle and start the interactive chat loop."""
    bundle = load_model_bundle()
    run_chat(bundle)


if __name__ == "__main__":
    main()
