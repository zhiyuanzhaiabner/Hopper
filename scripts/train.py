"""Train and evaluate Standard V2 vs. Hybrid V2 (B/C masking on calculation) policies."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "Training_data" / "refined" / "claude_physics_dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "hopper_v0_best.joblib"
REPORT_PATH = PROJECT_ROOT / "reports" / "hybrid_metrics.txt"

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

RANDOM_BASELINE = 0.25
OVERALL_MAJORITY_BASELINE = 1.0 / 3.0


def _unique_extreme(row: pd.Series, find_max: bool) -> str:
    """Return 'A'..'D' if there is a strict unique max/min option length, else 'TIE'."""
    values = [int(row[col]) for col in OPTION_LEN_COLS]
    target = max(values) if find_max else min(values)
    winners = [LABELS[idx] for idx, val in enumerate(values) if val == target]
    return winners[0] if len(winners) == 1 else "TIE"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add V2 option-length features row-wise before any train/test split."""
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

    check_cols = V2_NUM_FEATURES
    if out[check_cols].isna().any().any() or np.isinf(out[check_cols].to_numpy()).any():
        raise ValueError("Engineered features contain NaN or infinite values.")

    return out


def build_v2_pipeline() -> Pipeline:
    """Create the winning V2 XGBoost (depth=3) preprocessing + classifier pipeline."""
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


def apply_hybrid_policy(probs: np.ndarray, question_types: pd.Series | np.ndarray) -> np.ndarray:
    """Mask A & D on calculation ('c') questions to pick B vs C; keep 4-class argmax on 't'."""
    preds = np.argmax(probs, axis=1)
    is_calc = np.asarray(question_types) == "c"
    bc_choice = np.where(probs[:, 1] >= probs[:, 2], 1, 2)
    return np.where(is_calc, bc_choice, preds)


def _split_type_accuracy(
    y_true: np.ndarray,
    preds: np.ndarray,
    qtypes: np.ndarray,
) -> tuple[float, float]:
    """Return (theory_t_acc, calc_c_acc)."""
    t_mask = qtypes == "t"
    c_mask = qtypes == "c"
    t_acc = float(accuracy_score(y_true[t_mask], preds[t_mask])) if t_mask.any() else 0.0
    c_acc = float(accuracy_score(y_true[c_mask], preds[c_mask])) if c_mask.any() else 0.0
    return t_acc, c_acc


def run_stratified_5fold(df: pd.DataFrame, y: np.ndarray) -> dict:
    """Evaluate Standard V2 vs. Hybrid V2 on Stratified 5-Fold CV."""
    X = df[V2_NUM_FEATURES + V2_CAT_FEATURES]
    qtypes = df["question_type"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    std_folds: list[float] = []
    hyb_folds: list[float] = []
    std_oof = np.empty(len(df), dtype=int)
    hyb_oof = np.empty(len(df), dtype=int)

    for train_idx, test_idx in skf.split(X, y):
        pipe = build_v2_pipeline()
        pipe.fit(X.iloc[train_idx], y[train_idx])
        probs = pipe.predict_proba(X.iloc[test_idx])

        p_std = np.argmax(probs, axis=1)
        p_hyb = apply_hybrid_policy(probs, qtypes[test_idx])
        std_oof[test_idx] = p_std
        hyb_oof[test_idx] = p_hyb

        std_folds.append(float(accuracy_score(y[test_idx], p_std)))
        hyb_folds.append(float(accuracy_score(y[test_idx], p_hyb)))

    std_t, std_c = _split_type_accuracy(y, std_oof, qtypes)
    hyb_t, hyb_c = _split_type_accuracy(y, hyb_oof, qtypes)

    return {
        "std_mean": float(np.mean(std_folds)),
        "std_std": float(np.std(std_folds)),
        "hyb_mean": float(np.mean(hyb_folds)),
        "hyb_std": float(np.std(hyb_folds)),
        "std_t": std_t,
        "std_c": std_c,
        "hyb_t": hyb_t,
        "hyb_c": hyb_c,
    }


def run_loso_cv(df: pd.DataFrame, y: np.ndarray) -> dict:
    """Evaluate Standard V2 vs. Hybrid V2 on 3-Fold Leave-One-Set-Out CV."""
    X = df[V2_NUM_FEATURES + V2_CAT_FEATURES]
    qtypes = df["question_type"].to_numpy()
    sets = ["Set A", "Set B", "Set C"]

    std_per_set: dict[str, dict[str, float]] = {}
    hyb_per_set: dict[str, dict[str, float]] = {}
    std_oof = np.empty(len(df), dtype=int)
    hyb_oof = np.empty(len(df), dtype=int)

    for holdout in sets:
        test_mask = (df["source_set"] == holdout).to_numpy()
        train_mask = ~test_mask

        pipe = build_v2_pipeline()
        pipe.fit(X.loc[train_mask], y[train_mask])
        probs = pipe.predict_proba(X.loc[test_mask])

        p_std = np.argmax(probs, axis=1)
        p_hyb = apply_hybrid_policy(probs, qtypes[test_mask])
        std_oof[test_mask] = p_std
        hyb_oof[test_mask] = p_hyb

        s_t, s_c = _split_type_accuracy(y[test_mask], p_std, qtypes[test_mask])
        h_t, h_c = _split_type_accuracy(y[test_mask], p_hyb, qtypes[test_mask])

        std_per_set[holdout] = {
            "all": float(accuracy_score(y[test_mask], p_std)),
            "t": s_t,
            "c": s_c,
        }
        hyb_per_set[holdout] = {
            "all": float(accuracy_score(y[test_mask], p_hyb)),
            "t": h_t,
            "c": h_c,
        }

    std_scores = [std_per_set[s]["all"] for s in sets]
    hyb_scores = [hyb_per_set[s]["all"] for s in sets]
    std_t, std_c = _split_type_accuracy(y, std_oof, qtypes)
    hyb_t, hyb_c = _split_type_accuracy(y, hyb_oof, qtypes)

    return {
        "std_per_set": std_per_set,
        "hyb_per_set": hyb_per_set,
        "std_mean": float(np.mean(std_scores)),
        "std_std": float(np.std(std_scores)),
        "hyb_mean": float(np.mean(hyb_scores)),
        "hyb_std": float(np.std(hyb_scores)),
        "std_t": std_t,
        "std_c": std_c,
        "hyb_t": hyb_t,
        "hyb_c": hyb_c,
        "std_oof": std_oof,
        "hyb_oof": hyb_oof,
    }


def main() -> None:
    """Benchmark Standard V2 vs. Hybrid V2, save hybrid artifact, and write report."""
    df_raw = pd.read_csv(DATA_CSV)
    df = engineer_features(df_raw)
    y_all = df["answer"].map(LABEL_TO_INT).to_numpy()

    cv5 = run_stratified_5fold(df, y_all)
    loso = run_loso_cv(df, y_all)

    # Fit final V2 pipeline on all 600 rows and save with hybrid policy metadata
    final_pipeline = build_v2_pipeline()
    final_pipeline.fit(df[V2_NUM_FEATURES + V2_CAT_FEATURES], y_all)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": final_pipeline,
            "tier": "V2",
            "tier_name": "Stem + Option Length Signals",
            "model_name": "XGB (depth=3)",
            "inference_policy": "standard",
            "policy_rules": {
                "all": "Standard 4-class argmax across A, B, C, D (Standard V2 outperformed Hybrid V2 on LOSO CV: 40.67% vs 38.50%)",
            },
            "labels": LABELS,
            "label_to_int": LABEL_TO_INT,
            "int_to_label": INT_TO_LABEL,
            "num_features": V2_NUM_FEATURES,
            "cat_features": V2_CAT_FEATURES,
            "cv5_standard_mean": cv5["std_mean"],
            "cv5_hybrid_mean": cv5["hyb_mean"],
            "loso_standard_mean": loso["std_mean"],
            "loso_hybrid_mean": loso["hyb_mean"],
            "loso_per_set_standard": {k: v["all"] for k, v in loso["std_per_set"].items()},
            "loso_per_set_hybrid": {k: v["all"] for k, v in loso["hyb_per_set"].items()},
        },
        MODEL_PATH,
    )

    t_sub = df[df["question_type"] == "t"]
    c_sub = df[df["question_type"] == "c"]
    t_dist = t_sub["answer"].value_counts().reindex(LABELS, fill_value=0).to_dict()
    c_dist = c_sub["answer"].value_counts().reindex(LABELS, fill_value=0).to_dict()

    std_ps = loso["std_per_set"]
    hyb_ps = loso["hyb_per_set"]

    lines = [
        "================================================================================",
        "hopper_v0 Hybrid Inference Policy Report (Standard V2 vs. Hybrid V2)",
        "================================================================================",
        f"Dataset: {DATA_CSV.name} ({len(df)} rows: Theory t={len(t_sub)}, Calculation c={len(c_sub)})",
        f"  - Theory (t) Answer Counts:      {t_dist}",
        f"  - Calculation (c) Answer Counts: {c_dist}",
        f"Random Baseline: 25.00% | Overall Majority Class (C): {OVERALL_MAJORITY_BASELINE*100:.2f}%",
        "",
        "--- 1. Hybrid Inference Policy ---",
        "  Base Model: V2 XGBoost (max_depth=3, n_estimators=150, lr=0.05)",
        "  Rule (question_type == 'c'): Mask A & D -> predict 'B' if P(B) >= P(C) else 'C'",
        "  Rule (question_type == 't'): Standard 4-class argmax across A, B, C, D",
        "",
        "--- 2. Overall & Type-Split Benchmark (Standard V2 vs. Hybrid V2) ---",
        "Policy      | 5-Fold CV (All) | 5F Theory | 5F Calc | Set A  | Set B  | Set C  | LOSO Mean ± Std | LOSO Theory | LOSO Calc",
        "------------+-----------------+-----------+---------+--------+--------+--------+-----------------+-------------+----------",
        f"Standard V2 | {cv5['std_mean']*100:5.2f}% ± {cv5['std_std']*100:4.2f}% | "
        f"{cv5['std_t']*100:7.2f}%  | {cv5['std_c']*100:6.2f}% | "
        f"{std_ps['Set A']['all']*100:5.2f}% | {std_ps['Set B']['all']*100:5.2f}% | {std_ps['Set C']['all']*100:5.2f}% | "
        f"{loso['std_mean']*100:5.2f}% ± {loso['std_std']*100:4.2f}% | "
        f"{loso['std_t']*100:9.2f}%  | {loso['std_c']*100:7.2f}%",
        f"Hybrid V2   | {cv5['hyb_mean']*100:5.2f}% ± {cv5['hyb_std']*100:4.2f}% | "
        f"{cv5['hyb_t']*100:7.2f}%  | {cv5['hyb_c']*100:6.2f}% | "
        f"{hyb_ps['Set A']['all']*100:5.2f}% | {hyb_ps['Set B']['all']*100:5.2f}% | {hyb_ps['Set C']['all']*100:5.2f}% | "
        f"{loso['hyb_mean']*100:5.2f}% ± {loso['hyb_std']*100:4.2f}% | "
        f"{loso['hyb_t']*100:9.2f}%  | {loso['hyb_c']*100:7.2f}%",
        "",
        f"Delta (Hybrid - Standard): 5-Fold CV={(cv5['hyb_mean']-cv5['std_mean'])*100:+.2f}%, "
        f"LOSO Mean={(loso['hyb_mean']-loso['std_mean'])*100:+.2f}%, "
        f"LOSO Calc={(loso['hyb_c']-loso['std_c'])*100:+.2f}%",
        f"Hybrid V2 vs. Baselines (LOSO): {(loso['hyb_mean']-RANDOM_BASELINE)*100:+.2f}% vs Random (25.00%), "
        f"{(loso['hyb_mean']-OVERALL_MAJORITY_BASELINE)*100:+.2f}% vs Majority (33.33%)",
        "",
        "--- 3. Per-Set LOSO Breakdown (Theory 't' vs. Calculation 'c') ---",
    ]

    for s in ["Set A", "Set B", "Set C"]:
        lines.append(
            f"  {s}: Standard (t={std_ps[s]['t']*100:5.2f}%, c={std_ps[s]['c']*100:5.2f}%, all={std_ps[s]['all']*100:5.2f}%) | "
            f"Hybrid (t={hyb_ps[s]['t']*100:5.2f}%, c={hyb_ps[s]['c']*100:5.2f}%, all={hyb_ps[s]['all']*100:5.2f}%)"
        )

    lines.extend(
        [
            "",
            "--- 4. Pooled 600-Row LOSO Classification Report: Standard V2 ---",
            classification_report(
                y_all,
                loso["std_oof"],
                labels=[0, 1, 2, 3],
                target_names=LABELS,
                digits=4,
                zero_division=0,
            ).rstrip(),
            "",
            "--- 5. Pooled 600-Row LOSO Classification Report: Hybrid V2 ---",
            classification_report(
                y_all,
                loso["hyb_oof"],
                labels=[0, 1, 2, 3],
                target_names=LABELS,
                digits=4,
                zero_division=0,
            ).rstrip(),
            "",
            f"Saved Winning Model Artifact (Standard V2, XGB depth=3): {MODEL_PATH}",
        ]
    )

    report_text = "\n".join(lines) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
