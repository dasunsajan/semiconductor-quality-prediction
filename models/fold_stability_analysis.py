from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"

oof_path = RESULTS_DIR / "nested_oof_scores.csv"
threshold_path = RESULTS_DIR / "optimal_thresholds.csv"

oof_data = pd.read_csv(oof_path)
threshold_data = pd.read_csv(threshold_path)

results = []

for model_name in oof_data["Model"].unique():

    model_data = oof_data[
        oof_data["Model"] == model_name
    ]

    threshold_row = threshold_data[
        threshold_data["Model"] == model_name
    ].iloc[0]

    threshold = float(
        threshold_row["Optimized Threshold"]
    )

    print("\n" + "=" * 65)
    print(f"{model_name} | Threshold: {threshold:.6f}")
    print("=" * 65)

    for fold in sorted(model_data["Outer_Fold"].unique()):

        fold_data = model_data[
            model_data["Outer_Fold"] == fold
        ]

        y_true = (
            fold_data["Actual_Label"]
            .astype(int)
            .map({-1: 0, 1: 1})
            .to_numpy()
        )
        scores = fold_data["OOF_Score"].astype(float).to_numpy()

        y_pred = (scores >= threshold).astype(int)

        precision = precision_score(
            y_true, y_pred, zero_division=0
        )

        recall = recall_score(
            y_true, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_true, y_pred, zero_division=0
        )

        ap = average_precision_score(
            y_true, scores
        )

        results.append({
            "Model": model_name,
            "Outer_Fold": fold,
            "Threshold": threshold,
            "Fail_Count": int((y_true == 1).sum()),
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Average_Precision": ap
        })

        print(
            f"Fold {fold} | "
            f"Fail count: {(y_true == 1).sum()} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"F1: {f1:.4f} | "
            f"AP: {ap:.4f}"
        )


results_df = pd.DataFrame(results)

output_path = RESULTS_DIR / "fold_stability_results.csv"

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("FOLD STABILITY SUMMARY")
print("=" * 65)

summary = results_df.groupby("Model")[
    ["Precision", "Recall", "F1", "Average_Precision"]
].agg(["mean", "std"])

print(summary.round(4))

print("\nResults saved to:")
print(output_path)
