from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Import the custom classifier class before loading saved models.
# Joblib needs this class to be available when deserializing
# the Gradient Boosting pipeline.
from models.hyperparameter_tuning import BalancedGradientBoostingClassifier

from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score
)
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedShuffleSplit,
    train_test_split
)

from models.model_pipeline import load_secom_data


# --------------------------------------------------
# Project paths and experiment configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "results" / "tuned_models"

OUTPUT_DIR = PROJECT_ROOT / "results" / "learning_curves"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TRAINING_FRACTIONS = [0.30, 0.50, 0.70, 0.85, 1.00]

N_SPLITS = 5

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "SVM": "svm.joblib",
    "Gradient Boosting": "gradient_boosting.joblib"
}


# --------------------------------------------------
# Load previously tuned models
# --------------------------------------------------

def load_tuned_models():

    models = {}

    for model_name, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Tuned model not found: {model_path}"
            )

        models[model_name] = joblib.load(model_path)

        print(f"Loaded: {model_name}")

    return models


# --------------------------------------------------
# Obtain continuous prediction scores
# --------------------------------------------------

def get_prediction_scores(model, X):

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(X)

        positive_index = list(model.classes_).index(1)

        return probabilities[:, positive_index]

    if hasattr(model, "decision_function"):

        scores = model.decision_function(X)

        positive_index = list(model.classes_).index(1)

        if len(model.classes_) == 2 and positive_index == 0:
            scores = -scores

        return scores

    raise ValueError(
        "Model does not support probability or decision scores."
    )


# --------------------------------------------------
# Calculate metrics
# --------------------------------------------------

def evaluate_model(model, X, y):

    predictions = model.predict(X)

    scores = get_prediction_scores(model, X)

    # Fail (+1) is the positive class.
    y_binary = (np.asarray(y) == 1).astype(int)

    average_precision = average_precision_score(
        y_binary,
        scores
    )

    balanced_accuracy = balanced_accuracy_score(
        y,
        predictions
    )

    return average_precision, balanced_accuracy


def get_stratified_subset_indices(y, sample_size, random_state):
    
    y = np.asarray(y)
    all_indices = np.arange(len(y))

    number_of_classes = len(np.unique(y))
    remaining_samples = len(y) - sample_size

    # Use all available samples if the requested subset
    # would leave too few samples for stratification.
    if remaining_samples < number_of_classes:
        return all_indices

    # Select a stratified subset.
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=sample_size,
        random_state=random_state
    )

    subset_indices, _ = next(
        splitter.split(all_indices, y)
    )

    return subset_indices


# --------------------------------------------------
# Run learning-curve experiment
# --------------------------------------------------

def run_learning_curves():

    print("=" * 65)
    print("LEARNING CURVE EXPERIMENT")
    print("=" * 65)

    # 1. Load original dataset
    X, y = load_secom_data()

    # 2. Reproduce the original 80/20 split
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining dataset:", X_train.shape)
    print("\nTraining class distribution:")
    print(y_train.value_counts())

    # 3. Load tuned pipelines
    tuned_models = load_tuned_models()

    # 4. Create stratified CV folds
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    folds = list(cv.split(X_train, y_train))

    # Use the smallest fold-training size so that
    # every fold can use the same sample counts.
    max_training_size = min(
        len(train_indices)
        for train_indices, _ in folds
    )

    training_sizes = sorted(set(
        max(1, int(fraction * max_training_size))
        for fraction in TRAINING_FRACTIONS
    ))

    print("\nTraining sample sizes:", training_sizes)

    all_results = []

    # 5. Evaluate every model
    for model_name, original_model in tuned_models.items():

        print("\n" + "=" * 65)
        print("Evaluating:", model_name)
        print("=" * 65)

        for fold_number, (train_indices, valid_indices) in enumerate(
            folds,
            start=1
        ):

            X_fold_train = X_train.iloc[train_indices]
            y_fold_train = y_train.iloc[train_indices]

            X_fold_valid = X_train.iloc[valid_indices]
            y_fold_valid = y_train.iloc[valid_indices]

            for size_index, sample_size in enumerate(training_sizes):
                subset_indices = get_stratified_subset_indices(
                    y=y_fold_train,
                    sample_size=sample_size,
                    random_state=(
                        RANDOM_STATE
                        + fold_number * 100
                        + size_index
                    )
                )

                X_subset = X_fold_train.iloc[subset_indices]
                y_subset = y_fold_train.iloc[subset_indices]

                # Clone removes the fitted state of the saved model.
                model = clone(original_model)

                # Fit all preprocessing steps and the classifier
                # using only this training subset.
                model.fit(X_subset, y_subset)

                # Training performance
                train_ap, train_balanced_accuracy = evaluate_model(
                    model,
                    X_subset,
                    y_subset
                )

                # Validation performance
                valid_ap, valid_balanced_accuracy = evaluate_model(
                    model,
                    X_fold_valid,
                    y_fold_valid
                )

                all_results.extend([
                    {
                        "Model": model_name,
                        "Training_Size": sample_size,
                        "Fold": fold_number,
                        "Dataset": "Training",
                        "Average_Precision": train_ap,
                        "Balanced_Accuracy": train_balanced_accuracy
                    },
                    {
                        "Model": model_name,
                        "Training_Size": sample_size,
                        "Fold": fold_number,
                        "Dataset": "Validation",
                        "Average_Precision": valid_ap,
                        "Balanced_Accuracy": valid_balanced_accuracy
                    }
                ])

                print(
                    f"Fold {fold_number} | "
                    f"Samples {sample_size} | "
                    f"Train AP {train_ap:.4f} | "
                    f"Validation AP {valid_ap:.4f}"
                )

    # 6. Save individual fold results
    results_df = pd.DataFrame(all_results)

    raw_path = OUTPUT_DIR / "learning_curve_results.csv"

    results_df.to_csv(raw_path, index=False)

    # 7. Calculate mean and standard deviation
    summary_df = (
        results_df
        .groupby(["Model", "Training_Size", "Dataset"])[
            ["Average_Precision", "Balanced_Accuracy"]
        ]
        .agg(["mean", "std"])
    )

    # Flatten MultiIndex column names.
    summary_df.columns = [
        f"{metric}_{statistic}".replace(" ", "_")
        for metric, statistic in summary_df.columns
    ]

    summary_df = summary_df.reset_index()

    summary_path = OUTPUT_DIR / "learning_curve_summary.csv"

    summary_df.to_csv(summary_path, index=False)

    # 8. Generate learning-curve plots
    plot_learning_curves(
        summary_df,
        metric="Average_Precision",
        filename="learning_curve_average_precision.png",
        title="Learning Curves - Average Precision"
    )

    plot_learning_curves(
        summary_df,
        metric="Balanced_Accuracy",
        filename="learning_curve_balanced_accuracy.png",
        title="Learning Curves - Balanced Accuracy"
    )

    print("\n" + "=" * 65)
    print("LEARNING CURVE EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nResults saved to:", OUTPUT_DIR)


# --------------------------------------------------
# Plot learning curves
# --------------------------------------------------


def plot_learning_curves(summary_df, metric, filename, title):

    fig, ax = plt.subplots(figsize=(10, 6))

    for model_name in MODEL_FILES:

        model_data = summary_df[
            summary_df["Model"] == model_name
        ]

        for dataset_name, label in [
            ("Training", "Training"),
            ("Validation", "Validation")
        ]:

            data = model_data[
                model_data["Dataset"] == dataset_name
            ].sort_values("Training_Size")

            x = data["Training_Size"].to_numpy()

            mean_column = f"{metric}_mean"
            std_column = f"{metric}_std"

            y_mean = data[mean_column].to_numpy()
            y_std = data[std_column].fillna(0).to_numpy()

            ax.plot(
                x,
                y_mean,
                marker="o",
                label=f"{model_name} - {label}"
            )

            ax.fill_between(
                x,
                y_mean - y_std,
                y_mean + y_std,
                alpha=0.12
            )

    ax.set_title(title)
    ax.set_xlabel("Number of Training Samples")
    ax.set_ylabel(metric.replace("_", " "))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_path = OUTPUT_DIR / filename

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print("Plot saved:", output_path)



if __name__ == "__main__":
    run_learning_curves()
