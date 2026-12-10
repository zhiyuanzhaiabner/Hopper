"""Simulate the blindfolded V2 model taking the unseen Set C exam (200 questions)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "Training_data" / "refined" / "claude_physics_dataset.csv"
SCORECARD_PATH = PROJECT_ROOT / "reports" / "set_c_exam_scorecard.txt"

LABELS = ["A", "B", "C", "D"]
LABEL_TO_INT = {label: idx for idx, label in enumerate(LABELS)}
INT_TO_LABEL = {idx: label for idx, label in enumerate(LABELS)}
OPTION_LEN_COLS = ["len_A", "len_B", "len_C", "len_D"]

V2_NUM_FEATURES = [
    "question_length",
    "len_A",
    "len_B",
    "len_C",
    "len_D",
    "mean_opt_len",
    "len_spread",
    "len_ratio_A",
    "len_ratio_B",
    "len_ratio_C",
    "len_ratio_D",
]
V2_CAT_FEATURES = ["question_type", "longest_opt", "shortest_opt"]


def _unique_extreme(row: pd.Series, find_max: bool) -> str:
    """Return 'A'..'D' if there is a strict unique max/min option length, else 'TIE'."""
    values = [int(row[col]) for col in OPTION_LEN_COLS]
    target = max(values) if find_max else min(values)
    winners = [LABELS[idx] for idx, val in enumerate(values) if val == target]
    return winners[0] if len(winners) == 1 else "TIE"


def engineer_v2_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add V2 blindfolded option-length features row-wise."""
    out = df.copy()
    opt_lens = out[OPTION_LEN_COLS].to_numpy(dtype=float)
    row_mean = opt_lens.mean(axis=1)

    out["mean_opt_len"] = row_mean
    out["len_spread"] = opt_lens.max(axis=1) - opt_lens.min(axis=1)

    for letter in LABELS:
        col = f"len_{letter}"
        out[f"len_ratio_{letter}"] = np.where(row_mean > 0, out[col] / row_mean, 0.0)

    out["longest_opt"] = out.apply(_unique_extreme, axis=1, find_max=True)
    out["shortest_opt"] = out.apply(_unique_extreme, axis=1, find_max=False)
    return out


def build_v2_pipeline() -> Pipeline:
    """Create the winning V2 XGBoost (depth=3) pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", V2_NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), V2_CAT_FEATURES),
        ]
    )
    clf = XGBClassifier(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        min_child_weight=3,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=1,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def format_blindfolded_cue(row: pd.Series) -> str:
    """Summarize the dominant blindfolded structural cue for a single question."""
    longest = row["longest_opt"]
    mean_len = float(row["mean_opt_len"])
    if longest != "TIE":
        val = int(row[f"len_{longest}"])
        return f"len_{longest}={val} vs mean={mean_len:.0f}"
    if int(row["len_spread"]) == 0:
        return f"all tied at {int(row['len_A'])} chars"
    max_len = max(int(row[col]) for col in OPTION_LEN_COLS)
    return f"tie max={max_len} vs mean={mean_len:.0f}"


def _acc_line(correct: int, total: int) -> str:
    pct = (correct / total * 100.0) if total else 0.0
    return f"{correct} / {total} ({pct:.2f}%)"


def main() -> None:
    """Train strictly on Set A + Set B, administer Set C, and save the scorecard."""
    df = engineer_v2_features(pd.read_csv(DATA_CSV))

    train_df = df[df["source_set"].isin(["Set A", "Set B"])].copy()
    exam_df = (
        df[df["source_set"] == "Set C"]
        .sort_values("question_num")
        .reset_index(drop=True)
    )
    assert len(train_df) == 400, f"Expected 400 training rows, got {len(train_df)}"
    assert len(exam_df) == 200, f"Expected 200 exam rows, got {len(exam_df)}"

    feature_cols = V2_NUM_FEATURES + V2_CAT_FEATURES
    y_train = train_df["answer"].map(LABEL_TO_INT).to_numpy()

    pipeline = build_v2_pipeline()
    pipeline.fit(train_df[feature_cols], y_train)

    records: list[dict] = []
    for idx in range(len(exam_df)):
        row_df = exam_df.iloc[[idx]]
        row = exam_df.iloc[idx]
        probs = pipeline.predict_proba(row_df[feature_cols])[0]
        pred_idx = int(np.argmax(probs))
        pred_letter = INT_TO_LABEL[pred_idx]
        conf = float(probs[pred_idx])
        actual = str(row["answer"])

        records.append(
            {
                "qnum": int(row["question_num"]),
                "qtype": str(row["question_type"]),
                "cue": format_blindfolded_cue(row),
                "pred": pred_letter,
                "conf": conf,
                "actual": actual,
                "passed": pred_letter == actual,
            }
        )

    res_df = pd.DataFrame(records)
    total_correct = int(res_df["passed"].sum())
    total_n = len(res_df)
    total_pct = total_correct / total_n * 100.0

    t_df = res_df[res_df["qtype"] == "t"]
    c_df = res_df[res_df["qtype"] == "c"]

    hi_df = res_df[res_df["conf"] >= 0.45]
    hi_t = hi_df[hi_df["qtype"] == "t"]
    hi_c = hi_df[hi_df["qtype"] == "c"]

    pred_counts = res_df["pred"].value_counts().reindex(LABELS, fill_value=0).to_dict()
    act_counts = res_df["actual"].value_counts().reindex(LABELS, fill_value=0).to_dict()

    lines = [
        "================================================================================",
        "hopper_v0 Mock Exam Scorecard — Unseen Set C (200 Questions)",
        "================================================================================",
        "Training Split:   Set A + Set B (400 questions) — ZERO Set C leakage",
        "Exam Split:       Set C (200 unseen questions, Q1-Q200)",
        "Model & Features: Standard V2 (XGBoost depth=3, blindfolded metadata only)",
        "",
        "--- 1. Final Exam Score ---",
        f"  Final Score:       {_acc_line(total_correct, total_n)}",
        "  Random Guessing:   50 / 200 (25.00%)",
        f"  Gain over Random:  +{total_correct - 50} questions (+{total_pct - 25.0:.2f}%)",
        "  Overall Maj (C):   33.33% (66.7 / 200)",
        "",
        "--- 2. Sub-Scores by Question Type ---",
        f"  Theory (t):        {_acc_line(int(t_df['passed'].sum()), len(t_df))}",
        f"  Calculation (c):   {_acc_line(int(c_df['passed'].sum()), len(c_df))}",
        "",
        "--- 3. High-Confidence Picks (Top Probability >= 45.0%) ---",
        f"  Overall (>=45%):   {_acc_line(int(hi_df['passed'].sum()), len(hi_df))} "
        f"[Coverage: {len(hi_df)}/{total_n} = {len(hi_df)/total_n*100:.1f}%]",
        f"    - Theory (t):    {_acc_line(int(hi_t['passed'].sum()), len(hi_t))}",
        f"    - Calc (c):      {_acc_line(int(hi_c['passed'].sum()), len(hi_c))}",
        "",
        "--- 4. Set C Answer Distribution (Predicted vs. Actual) ---",
        f"  Predicted Counts:  {pred_counts}",
        f"  Actual Counts:     {act_counts}",
        "",
        "--- 5. Sample Question-by-Question Log (Set C: Q1 - Q15) ---",
        "Q#  | Type | Blindfolded Cue          | Model Pick (Conf) | Actual | Result",
        "----+------+--------------------------+-------------------+--------+-------",
    ]

    for _, r in res_df.head(15).iterrows():
        status = "PASS" if r["passed"] else "FAIL"
        pick_str = f"{r['pred']} ({r['conf']*100:5.1f}%)"
        lines.append(
            f"Q{r['qnum']:<2} | {r['qtype']:<4} | {r['cue']:<24} | {pick_str:<17} | {r['actual']:<6} | {status}"
        )

    report_text = "\n".join(lines) + "\n"
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
