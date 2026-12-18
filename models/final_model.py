from pathlib import Path

import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split

from models.model_pipeline import load_secom_data


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

TUNED_MODEL_PATH = (
    RESULTS_DIR / "tuned_models" / "svm.joblib"
)

THRESHOLD_PATH = (
    RESULTS_DIR / "optimal_thresholds.csv"
)

FINAL_MODEL_DIR = RESULTS_DIR / "final_model"
FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

FINAL_MODEL_PATH = (
    FINAL_MODEL_DIR / "svm_final.joblib"
)


# --------------------------------------------------
# Train and save the final SVM
# --------------------------------------------------

def train_final_model():

    print("=" * 65)
    print("FINAL SVM MODEL TRAINING")
    print("=" * 65)

    # 1. Load dataset
    X, y = load_secom_data()

    print("\nDataset shape:", X.shape)
    print("Class distribution:")
    print(y.value_counts())

    # 2. Recreate the original training/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining data:", X_train.shape)
    print("Testing data:", X_test.shape)

    # 3. Load the previously tuned SVM pipeline
    tuned_model = joblib.load(TUNED_MODEL_PATH)

    print("\nLoaded tuned SVM model.")

    # 4. Clone the pipeline.
    # This keeps the selected hyperparameters and preprocessing
    # configuration but removes the previous fitted state.
    final_model = clone(tuned_model)

    # 5. Fit using the complete training split
    print("\nFitting final SVM on the complete training split...")

    final_model.fit(X_train, y_train)

    print("Final SVM training completed.")

    # 6. Load the optimized threshold
    threshold_data = pd.read_csv(THRESHOLD_PATH)

    svm_threshold = threshold_data.loc[
        threshold_data["Model"] == "SVM",
        "Optimized Threshold"
    ]

    if len(svm_threshold) != 1:
        raise ValueError(
            "Could not find exactly one optimized SVM threshold."
        )

    threshold = float(svm_threshold.iloc[0])

    # 7. Verify the fitted model
    print("\nModel classes:", final_model.classes_)
    print("Selected threshold:", threshold)
    print(
        "Selected SVM parameters:",
        final_model.named_steps["classifier"].get_params()
    )

    # 8. Package model and threshold together
    final_artifact = {
        "model": final_model,
        "threshold": threshold,
        "model_name": "SVM",
        "score_method": "decision_function",
        "pass_label": -1,
        "fail_label": 1,
        "n_features": X_train.shape[1]
    }

    # 9. Save final artifact
    joblib.dump(final_artifact, FINAL_MODEL_PATH)

    print("\n" + "=" * 65)
    print("FINAL MODEL SAVED SUCCESSFULLY")
    print("=" * 65)

    print("Model path:", FINAL_MODEL_PATH)
    print("Threshold:", threshold)
    print("Training observations:", len(X_train))
    print("Input features:", X_train.shape[1])


if __name__ == "__main__":
    train_final_model()
