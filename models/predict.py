from pathlib import Path

import argparse
import joblib
import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "results"
    / "final_model"
    / "svm_final.joblib"
)


# --------------------------------------------------
# Prediction function
# --------------------------------------------------

def predict_dataframe(data):

    # Load final model and threshold
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    threshold = artifact["threshold"]

    expected_features = artifact["n_features"]

    # Validate input
    if data.shape[1] != expected_features:
        raise ValueError(
            f"Expected {expected_features} features, "
            f"but received {data.shape[1]}."
        )

    # Generate SVM decision scores
    scores = model.decision_function(data)

    # Apply the selected threshold
    predicted_labels = [
        1 if score >= threshold else -1
        for score in scores
    ]

    # Convert labels to readable class names
    predicted_classes = [
        "Fail" if label == 1 else "Pass"
        for label in predicted_labels
    ]

    # Create results DataFrame
    results = pd.DataFrame({
        "Decision_Score": scores,
        "Predicted_Label": predicted_labels,
        "Predicted_Class": predicted_classes
    })

    return results


# --------------------------------------------------
# Predict from a SECOM-format file
# --------------------------------------------------

def predict_file(input_path, output_path):

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    # SECOM data uses whitespace-separated values
    data = pd.read_csv(
        input_path,
        sep=r"\s+",
        header=None
    )

    print("Input data shape:", data.shape)

    # Generate predictions
    results = predict_dataframe(data)

    # Save predictions
    results.to_csv(output_path, index=False)

    print("\nPrediction summary:")
    print(results["Predicted_Class"].value_counts())

    print("\nPredictions saved to:")
    print(output_path)


# --------------------------------------------------
# Main program
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Predict semiconductor quality using final SVM."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to a whitespace-separated SECOM feature file."
    )

    parser.add_argument(
        "--output",
        default="results/final_predictions.csv",
        help="Path to save prediction results."
    )

    args = parser.parse_args()

    predict_file(
        input_path=args.input,
        output_path=args.output
    )
