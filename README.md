# Semiconductor Manufacturing Quality Prediction

**Machine Learning Mini Project — Group 29**  
University of Ruhuna

## 1. Project Overview

This project investigates machine learning techniques for predicting semiconductor manufacturing quality using the UCI SECOM dataset.

The objective is to classify semiconductor manufacturing samples into two categories:

- **Pass (-1):** The sample passes quality inspection.
- **Fail (+1):** The sample fails quality inspection.

A major challenge is the imbalance between the two classes. Since defective samples are much less frequent, the project emphasizes minority-class detection rather than relying only on overall accuracy.

## 2. Dataset

**Dataset:** [SECOM — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/179/secom)

| Property | Description |
|---|---|
| Observations | 1,567 |
| Original features | 590 |
| Pass samples | 1,463 |
| Fail samples | 104 |
| Target labels | -1 and +1 |

The dataset contains missing values and a highly imbalanced target distribution.

Download the dataset and place these files inside the `data/` directory:

- `secom.data`
- `secom_labels.data`

The dataset files are excluded from Git.

## 3. Data Preprocessing

The project uses a Scikit-learn pipeline containing the following operations:

1. **Missing-value filtering:** Removes features with more than 50% missing values.
2. **Median imputation:** Replaces missing values using the median.
3. **Variance filtering:** Removes features with zero variance.
4. **Feature selection:** Uses ANOVA F-test feature selection to retain 15 features.
5. **Feature scaling:** Applies StandardScaler.

Preprocessing is included inside the model pipeline so that transformations are fitted using the relevant training data during cross-validation. This helps reduce data leakage.

## 4. Machine Learning Models

Five classification algorithms are investigated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)
5. Gradient Boosting

Class imbalance is considered during model development where applicable.

## 5. Model Evaluation and Experiments

The following metrics are used:

- Accuracy
- Precision
- Recall
- F1-score
- Balanced Accuracy
- Average Precision (AP)

Accuracy alone is insufficient for this dataset because the Fail class is underrepresented.

### Repeated Stratified Cross-Validation

Repeated Stratified 5-Fold Cross-Validation with 3 repetitions is used to compare the five classification models.

### Nested Cross-Validation

Nested Stratified Cross-Validation is used to evaluate Logistic Regression with hyperparameter selection:

- Outer cross-validation: 5 folds
- Inner cross-validation: 3 folds

### Hyperparameter Tuning

RandomizedSearchCV is used to tune:

- Logistic Regression
- Support Vector Machine
- Gradient Boosting

Average Precision is used as the hyperparameter optimization metric.

### Threshold Optimization

The project investigates classification thresholds using nested out-of-fold (OOF) scores generated from the training data.

The threshold is selected to maximize the Fail-class F1-score. Fold-wise performance is also examined to understand the stability of the selected models.

## 6. Final Model

The Support Vector Machine (SVM) is selected as the provisional final model based on its out-of-fold Fail-class recall and F1-score, together with its fold-to-fold stability.

The final model is refitted using the complete training split and saved as:

`results/final_model/svm_final.joblib`

The artifact contains the fitted model and its selected decision threshold.

### Final SVM out-of-fold performance

| Metric | Mean |
|---|---:|
| Fail Precision | 0.1617 |
| Fail Recall | 0.5662 |
| Fail F1-score | 0.2513 |
| Average Precision | 0.1814 |

These are fold-wise out-of-fold results, not independent test-set estimates.

**Important limitations:** The SVM has relatively low Fail-class precision, meaning that it produces false alarms. The selected threshold is obtained from pooled out-of-fold scores and applied to a refitted model, so its transfer to that model's score scale has not been independently validated. The test split was used during earlier experiments and should therefore be treated as exploratory rather than as an unbiased final estimate of generalization performance.

## 7. Prediction

The project includes a prediction script that loads the saved SVM artifact and predicts Pass or Fail labels for new observations.

Run the following command from the project root:

```bash
python -m models.predict --input data/secom.data --output results/final_predictions.csv
```

The output CSV contains:

- `Decision_Score`
- `Predicted_Label`
- `Predicted_Class`

The input must contain 590 features per observation in the same feature order as the original SECOM dataset.

## 8. Automated Testing

Automated tests are provided using pytest.

Run the tests from the project root:

```bash
python -m pytest -v
```

The prediction tests check:

- Final model artifact availability.
- Prediction output dimensions.
- Expected output columns.
- Valid predicted labels and classes.
- Numeric decision scores.
- Handling of an invalid feature count.

## 9. Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Jupyter / IPykernel
- Pytest

## 10. Project Structure

```text
semiconductor-quality-prediction/
│
├── data/
│   ├── secom.data
│   └── secom_labels.data
│
├── models/
│   ├── model_pipeline.py
│   ├── logistic_regression.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   ├── svm.py
│   ├── gradient_boosting.py
│   ├── cross_validation.py
│   ├── hyperparameter_tuning.py
│   ├── evaluate_tuned_models.py
│   ├── threshold_optimization.py
│   ├── fold_stability_analysis.py
│   ├── final_model.py
│   ├── predict.py
│   ├── learning_curves.py
│   ├── visualize_cv_results.py
│   ├── visualize_final_results.py
│   └── create_final_summary.py
│
├── preprocessing/
│   ├── preprocessing.py
│   └── preprocessing_analysis.ipynb
│
├── notebooks/
│
├── results/
│   ├── final_model/
│   │   └── svm_final.joblib
│   ├── tuned_models/
│   ├── learning_curves/
│   └── experiment results and visualizations
│
├── tests/
│   └── test_prediction.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 11. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/dasunsajan/semiconductor-quality-prediction.git
cd semiconductor-quality-prediction
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run experiments

Run repeated cross-validation:

```bash
python -m models.cross_validation
```

Run hyperparameter tuning:

```bash
python -m models.hyperparameter_tuning
```

Evaluate tuned models:

```bash
python -m models.evaluate_tuned_models
```

Run threshold optimization:

```bash
python -m models.threshold_optimization
```

Run fold stability analysis:

```bash
python -m models.fold_stability_analysis
```

Create the final model artifact:

```bash
python -m models.final_model
```

Generate predictions:

```bash
python -m models.predict --input data/secom.data --output results/final_predictions.csv
```

Run automated tests:

```bash
python -m pytest -v
```

## 12. Group Information

**Group 29**  
University of Ruhuna  
Machine Learning Mini Project
