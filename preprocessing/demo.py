from models.model_pipeline import load_secom_data
from preprocessing.preprocessing import create_preprocessing_pipeline

print("=" * 60)
print("SEMICONDUCTOR DATA PREPROCESSING")
print("=" * 60)

# 1. Load dataset
X, y = load_secom_data()

print("\n1. ORIGINAL DATASET")
print("Dataset shape:", X.shape)
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Missing values:", X.isnull().sum().sum())

# 2. Create and fit preprocessing pipeline
pipeline = create_preprocessing_pipeline(k=15)
pipeline.fit(X, y)

# 3. Missing-value filtering
X_filtered = pipeline.named_steps["missing_filter"].transform(X)

print("\n2. AFTER MISSING-VALUE FILTERING")
print("Remaining features:", X_filtered.shape[1])

# 4. Median imputation
X_imputed = pipeline.named_steps["imputer"].transform(X_filtered)

print("\n3. AFTER MEDIAN IMPUTATION")
print("Shape:", X_imputed.shape)
print("Remaining missing values:", __import__("numpy").isnan(X_imputed).sum())

# 5. Variance filtering
X_variance = pipeline.named_steps["variance_filter"].transform(X_imputed)

print("\n4. AFTER ZERO-VARIANCE FILTERING")
print("Remaining features:", X_variance.shape[1])

# 6. Feature selection
X_selected = pipeline.named_steps["feature_selection"].transform(X_variance)

print("\n5. AFTER ANOVA FEATURE SELECTION")
print("Selected features:", X_selected.shape[1])

# 7. Standardization
X_scaled = pipeline.named_steps["scaler"].transform(X_selected)

print("\n6. AFTER STANDARD SCALING")
print("Final dataset shape:", X_scaled.shape)
print("Mean of scaled features:", round(X_scaled.mean(), 4))
print("Standard deviation:", round(X_scaled.std(), 4))

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)
