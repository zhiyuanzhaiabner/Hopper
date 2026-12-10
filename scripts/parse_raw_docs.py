"""Parse raw .docx physics exam files into a unified tabular CSV dataset."""

from __future__ import annotations

import re
from pathlib import Path

import docx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "Training_data" / "raw"
OUTPUT_CSV = PROJECT_ROOT / "Training_data" / "refined" / "claude_physics_dataset.csv"

QUESTION_PATTERN = re.compile(
    r"^(\d+)\.\s+(.*?)\n\s*(?:\(A\)|A\.)\s*(.*?)\n\s*(?:\(B\)|B\.)\s*(.*?)\n\s*(?:\(C\)|C\.)\s*(.*?)\n\s*(?:\(D\)|D\.)\s*(.*)$",
    re.DOTALL,
)
ORDINAL_PATTERN = re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE)
SINGLE_ANSWER_PATTERN = re.compile(r"(?:Q(\d+):|(\d+)\.|(\d+)-)\s*([A-D])\b")
RANGE_ANSWER_PATTERN = re.compile(r"(\d+)\s*[–-]\s*(\d+)\s*:\s*([A-D,\s]+)")


DECIMAL_PATTERN = re.compile(r"\d?\.\d")
MINUS_CHARS = ("-", "\u2212", "\u207b")
QUALIFYING_PUNCT = (",", "(", ")", ";", ":")


def extract_option_features(opt: str, letter: str) -> dict[str, int]:
    """Extract blindfolded structural counts/flags for a single option string."""
    return {
        f"len_{letter}": len(opt),
        f"digits_{letter}": sum(ch.isascii() and ch.isdigit() for ch in opt),
        f"has_decimal_{letter}": 1 if DECIMAL_PATTERN.search(opt) else 0,
        f"has_minus_{letter}": 1 if any(ch in opt for ch in MINUS_CHARS) else 0,
        f"punct_{letter}": sum(opt.count(ch) for ch in QUALIFYING_PUNCT),
    }


def classify_question_type(stem: str) -> str:
    """Return 'c' if the stem contains numeric values for calculation, else 't'."""
    cleaned = ORDINAL_PATTERN.sub("", stem)
    return "c" if re.search(r"[0-9]", cleaned) else "t"


def parse_answer_key(paragraphs: list[str]) -> tuple[dict[int, str], list[str]]:
    """Extract question_num -> answer letter mappings from answer-key paragraphs."""
    ak_text = "\n".join(paragraphs)
    answers: dict[int, str] = {}
    warnings: list[str] = []

    for match in RANGE_ANSWER_PATTERN.finditer(ak_text):
        start, end = int(match.group(1)), int(match.group(2))
        letters = re.findall(r"[A-D]", match.group(3))
        expected = end - start + 1
        if len(letters) != expected:
            warnings.append(
                f"Range {start}-{end} expected {expected} answers, found {len(letters)}"
            )
            continue
        for offset, letter in enumerate(letters):
            answers[start + offset] = letter

    for match in SINGLE_ANSWER_PATTERN.finditer(ak_text):
        qnum = int(match.group(1) or match.group(2) or match.group(3))
        answers[qnum] = match.group(4)

    return answers, warnings


def parse_docx_file(doc_path: Path) -> tuple[list[dict], list[str]]:
    """Parse one raw .docx exam file into structured question records and warnings."""
    document = docx.Document(str(doc_path))
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    source_set = doc_path.stem
    warnings: list[str] = []

    ak_indices = [
        idx for idx, text in enumerate(paragraphs) if text.lower().startswith("answer key")
    ]
    if not ak_indices:
        return [], [f"{doc_path.name}: Could not locate 'Answer Key' section"]

    ak_idx = ak_indices[0]
    answers, ak_warnings = parse_answer_key(paragraphs[ak_idx + 1 :])
    warnings.extend(f"{doc_path.name}: {w}" for w in ak_warnings)

    records: list[dict] = []
    seen_qnums: set[int] = set()

    for text in paragraphs[:ak_idx]:
        if not re.match(r"^\d+\.\s", text):
            continue
        match = QUESTION_PATTERN.match(text)
        if not match:
            warnings.append(f"{doc_path.name}: Failed to parse question block: {text[:80]!r}")
            continue

        qnum = int(match.group(1))
        stem = match.group(2).strip()
        opt_a, opt_b, opt_c, opt_d = (match.group(i).strip() for i in range(3, 7))
        answer = answers.get(qnum)
        if answer is None:
            warnings.append(f"{doc_path.name}: Missing answer key entry for Q{qnum}")

        seen_qnums.add(qnum)
        record = {
            "source_set": source_set,
            "question_num": qnum,
            "question_text": stem,
            "question_length": len(stem),
            "question_type": classify_question_type(stem),
            "mod_8": qnum % 8,
            "mod_4": qnum % 4,
            "answer": answer,
        }
        for letter, opt_text in zip(("A", "B", "C", "D"), (opt_a, opt_b, opt_c, opt_d)):
            record.update(extract_option_features(opt_text, letter))
        records.append(record)

    unused_keys = sorted(set(answers.keys()) - seen_qnums)
    if unused_keys:
        warnings.append(f"{doc_path.name}: Answer key entries without matching questions: {unused_keys}")

    return records, warnings


def main() -> None:
    """Parse all raw .docx files, save unified CSV, and print verification summary."""
    raw_files = sorted(
        p for p in RAW_DIR.glob("*.docx") if not p.name.startswith("~$")
    )
    if not raw_files:
        raise FileNotFoundError(f"No .docx files found in {RAW_DIR}")

    all_records: list[dict] = []
    all_warnings: list[str] = []
    per_file_counts: dict[str, int] = {}

    for doc_path in raw_files:
        records, warnings = parse_docx_file(doc_path)
        per_file_counts[doc_path.name] = len(records)
        all_records.extend(records)
        all_warnings.extend(warnings)

    columns = [
        "source_set",
        "question_num",
        "question_text",
        "question_length",
        "question_type",
        "len_A",
        "len_B",
        "len_C",
        "len_D",
        "mod_8",
        "mod_4",
        "answer",
        "digits_A",
        "digits_B",
        "digits_C",
        "digits_D",
        "has_decimal_A",
        "has_decimal_B",
        "has_decimal_C",
        "has_decimal_D",
        "has_minus_A",
        "has_minus_B",
        "has_minus_C",
        "has_minus_D",
        "punct_A",
        "punct_B",
        "punct_C",
        "punct_D",
    ]
    df = pd.DataFrame(all_records, columns=columns)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print("=== Extraction Summary ===")
    for fname, count in per_file_counts.items():
        print(f"  {fname}: {count} rows")
    print(f"  Total rows: {len(df)}")
    print(f"  Saved CSV: {OUTPUT_CSV}")

    print("\n=== Missing Values & Parsing Mismatches ===")
    null_counts = df.isna().sum()
    non_zero_nulls = null_counts[null_counts > 0]
    if non_zero_nulls.empty:
        print("  Missing values: None (0 nulls across all columns)")
    else:
        print(non_zero_nulls.to_string())

    if all_warnings:
        print("  Warnings:")
        for w in all_warnings:
            print(f"    - {w}")
    else:
        print("  Parsing mismatches/warnings: None")

    print("\n=== Overall Answer Distribution ===")
    dist = df["answer"].value_counts().reindex(["A", "B", "C", "D"], fill_value=0)
    dist_pct = (dist / len(df) * 100).round(2)
    for letter in ["A", "B", "C", "D"]:
        print(f"  {letter}: {dist[letter]:>3d} ({dist_pct[letter]:5.2f}%)")

    print("\n=== Cross-Tabulation: mod_8 (0-7) vs. answer (A-D) ===")
    ct = pd.crosstab(df["mod_8"], df["answer"]).reindex(
        index=range(8), columns=["A", "B", "C", "D"], fill_value=0
    )
    print(ct.to_string())


if __name__ == "__main__":
    main()
