import numpy as np
import pytest

from models.predict import predict_dataframe, MODEL_PATH
from models.model_pipeline import load_secom_data


@pytest.fixture
def sample_data():
    """Load five real SECOM observations for prediction tests."""
    X, _ = load_secom_data()
    return X.iloc[:5].copy()


def test_final_model_exists():
    """Check that the final model artifact exists."""
    assert MODEL_PATH.exists()


def test_prediction_output_shape(sample_data):
    """Check that five input observations produce five predictions."""
    results = predict_dataframe(sample_data)

    assert len(results) == 5


def test_prediction_output_columns(sample_data):
    """Check that all expected output columns are present."""
    results = predict_dataframe(sample_data)

    expected_columns = [
        "Decision_Score",
        "Predicted_Label",
        "Predicted_Class"
    ]

    assert list(results.columns) == expected_columns


def test_predicted_labels_are_valid(sample_data):
    """Check that predictions use the original SECOM labels."""
    results = predict_dataframe(sample_data)

    assert set(results["Predicted_Label"]).issubset({-1, 1})


def test_predicted_classes_are_valid(sample_data):
    """Check that predictions return Pass or Fail."""
    results = predict_dataframe(sample_data)

    assert set(results["Predicted_Class"]).issubset(
        {"Pass", "Fail"}
    )


def test_decision_scores_are_numeric(sample_data):
    """Check that all decision scores are valid numbers."""
    results = predict_dataframe(sample_data)

    assert np.isfinite(
        results["Decision_Score"].to_numpy()
    ).all()


def test_invalid_feature_count():
    """Check that incorrect input dimensions raise an error."""
    invalid_data = np.zeros((2, 589))

    with pytest.raises(ValueError, match="Expected 590 features"):
        predict_dataframe(invalid_data)
