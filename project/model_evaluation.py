from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import dump, load
from scipy import sparse

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score


# ---------------------------------------------------------------------------
# 1. Project paths and settings
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BASE_DIR / "project"
FIGURE_DIR = BASE_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = PROJECT_DIR / "model_results.joblib"
DATA_PATH = PROJECT_DIR / "preprocessed_data.joblib"

RANDOM_STATE = 42
N_SPLITS = 3


# ---------------------------------------------------------------------------
# 2. Load saved models and preprocessed data
# ---------------------------------------------------------------------------
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model results file not found: {MODEL_PATH}")
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Preprocessed data file not found: {DATA_PATH}")

model_data = load(MODEL_PATH)
processed_data = load(DATA_PATH)

models = model_data["models"]
X_train = processed_data["X_train"]
X_test = processed_data["X_test"]
y_train = np.asarray(processed_data["y_train"]).ravel()
y_test = np.asarray(processed_data["y_test"]).ravel()
preprocessor = processed_data["preprocessor"]
feature_names = np.asarray(processed_data["feature_names"], dtype=object)

if "Random Forest" not in models:
    raise KeyError("'Random Forest' was not found in model_results.joblib['models']")

original_rf = models["Random Forest"]

print("Data loaded successfully!")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)


# ---------------------------------------------------------------------------
# 3. Chronological cross-validation of original Random Forest
# ---------------------------------------------------------------------------
tscv = TimeSeriesSplit(n_splits=N_SPLITS)

print("\nEvaluating original Random Forest with TimeSeriesSplit...")
original_cv_model = clone(original_rf)
# Keep estimator-level parallelism to one worker because CV itself is parallel.
if "n_jobs" in original_cv_model.get_params():
    original_cv_model.set_params(n_jobs=1)

original_cv_scores = cross_val_score(
    estimator=original_cv_model,
    X=X_train,
    y=y_train,
    cv=tscv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
original_cv_rmse = float(-original_cv_scores.mean())
original_cv_std = float(original_cv_scores.std())

print(f"Original CV RMSE: {original_cv_rmse:.4f} (+/- {original_cv_std:.4f})")


# ---------------------------------------------------------------------------
# 4. Tune a smaller Random Forest parameter search
# ---------------------------------------------------------------------------
param_distributions = {
    "n_estimators": [100, 150],
    "max_depth": [12, 20],
    "min_samples_leaf": [2, 4],
    "max_features": ["sqrt", 0.7],
}

search_estimator = RandomForestRegressor(
    random_state=RANDOM_STATE,
    n_jobs=1,
)

search = RandomizedSearchCV(
    estimator=search_estimator,
    param_distributions=param_distributions,
    n_iter=4,
    scoring="neg_root_mean_squared_error",
    cv=tscv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=2,
    refit=False,
    return_train_score=True,
    error_score="raise",
)

print("\nStarting Random Forest hyperparameter tuning...")
search.fit(X_train, y_train)

best_params = search.best_params_
tuned_cv_rmse = float(-search.best_score_)
tuned_cv_std = float(search.cv_results_["std_test_score"][search.best_index_])

print("\nBest parameters:")
print(best_params)
print(f"Tuned CV RMSE: {tuned_cv_rmse:.4f} (+/- {tuned_cv_std:.4f})")

cv_results = pd.DataFrame(search.cv_results_)
cv_results.to_csv(PROJECT_DIR / "hyperparameter_results.csv", index=False)


# ---------------------------------------------------------------------------
# 5. Fit the selected candidate on the full training partition
# ---------------------------------------------------------------------------
# Model/configuration selection is based on training-only cross-validation.
# The test set is not used to choose between these two configurations.
if tuned_cv_rmse < original_cv_rmse:
    final_model_name = "Tuned Random Forest"
    selected_params = best_params
    print("\nTuned Random Forest has the lower CV RMSE; selecting it.")
else:
    final_model_name = "Original Random Forest"
    selected_params = original_rf.get_params(deep=False)
    print("\nOriginal Random Forest has the lower CV RMSE; selecting it.")

# Refit the selected configuration on all training observations.
# This defines final_model before any later prediction/importance code uses it.
model_params = {
    k: v
    for k, v in selected_params.items()
    if k in RandomForestRegressor().get_params(deep=False)
    and k not in {"random_state", "n_jobs"}
}

final_model = RandomForestRegressor(
    **model_params,
    random_state=RANDOM_STATE,
    n_jobs=1,
)
final_model.fit(X_train, y_train)


# ---------------------------------------------------------------------------
# 6. One final evaluation on the existing test partition
# ---------------------------------------------------------------------------
y_pred = final_model.predict(X_test)
residuals = y_test - y_pred

mae = float(mean_absolute_error(y_test, y_pred))
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
r2 = float(r2_score(y_test, y_pred))
mean_residual = float(np.mean(residuals))
median_residual = float(np.median(residuals))
residual_std = float(np.std(residuals))

print("\n========== FINAL MODEL EVALUATION ==========")
print("Selected model:", final_model_name)
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2: {r2:.4f}")
print(f"Mean residual: {mean_residual:.4f}")
print(f"Median residual: {median_residual:.4f}")
print(f"Residual standard deviation: {residual_std:.4f}")
print(f"Minimum residual: {np.min(residuals):.4f}")
print(f"Maximum residual: {np.max(residuals):.4f}")


# ---------------------------------------------------------------------------
# 7. Save residual data and create diagnostic charts
# ---------------------------------------------------------------------------
residual_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred,
    "Residual": residuals,
})
residual_df.to_csv(PROJECT_DIR / "residual_analysis.csv", index=False)

# 7a. Actual versus predicted
plt.figure(figsize=(9, 7))
plt.scatter(y_test, y_pred, alpha=0.3)
plot_min = float(min(np.min(y_test), np.min(y_pred)))
plot_max = float(max(np.max(y_test), np.max(y_pred)))
plt.plot([plot_min, plot_max], [plot_min, plot_max], linestyle="--", label="Perfect prediction")
plt.title(f"Actual vs Predicted Bike Rentals - {final_model_name}")
plt.xlabel("Actual rental count")
plt.ylabel("Predicted rental count")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "10_actual_vs_predicted.png", dpi=150)
plt.close()

# 7b. Residual distribution
plt.figure(figsize=(10, 6))
sns.histplot(residuals, bins=40, kde=True)
plt.axvline(0, linestyle="--", label="Zero residual")
plt.title("Distribution of Model Residuals")
plt.xlabel("Residual (actual - predicted)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "11_residual_distribution.png", dpi=150)
plt.close()

# 7c. Residuals versus predicted values
plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, alpha=0.3)
plt.axhline(0, linestyle="--")
plt.title("Residuals vs Predicted Values")
plt.xlabel("Predicted rental count")
plt.ylabel("Residual (actual - predicted)")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "12_residuals_vs_predicted.png", dpi=150)
plt.close()


# ---------------------------------------------------------------------------
# 8. Permutation feature importance
# ---------------------------------------------------------------------------
print("\nCalculating permutation feature importance...")

# scikit-learn's permutation_importance in the user's environment rejected
# the CSR sparse matrix. The test matrix is small (3,488 x 58), so convert it.
if sparse.issparse(X_test):
    X_test_for_importance = X_test.toarray()
else:
    X_test_for_importance = np.asarray(X_test)

# The model uses one worker so permutation_importance can parallelize safely.
importance_result = permutation_importance(
    estimator=final_model,
    X=X_test_for_importance,
    y=y_test,
    n_repeats=5,
    random_state=RANDOM_STATE,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)

if len(feature_names) != importance_result.importances_mean.shape[0]:
    raise ValueError(
        "Feature-name count does not match the transformed feature count: "
        f"{len(feature_names)} vs {importance_result.importances_mean.shape[0]}"
    )

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_result.importances_mean,
    "Std": importance_result.importances_std,
}).sort_values("Importance", ascending=False)

importance_df.to_csv(PROJECT_DIR / "feature_importance.csv", index=False)

print("\nTop 15 important encoded features:")
print(importance_df.head(15).round(4).to_string(index=False))

# Plot top 15 features
plot_features = importance_df.head(15).sort_values("Importance", ascending=True)
plt.figure(figsize=(11, 8))
plt.barh(
    plot_features["Feature"].astype(str),
    plot_features["Importance"],
    xerr=plot_features["Std"],
)
plt.title("Top 15 Features - Permutation Importance")
plt.xlabel("Increase in RMSE after permutation")
plt.ylabel("Encoded feature")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "13_feature_importance.png", dpi=150)
plt.close()


# ---------------------------------------------------------------------------
# 9. Save final results and model artifact
# ---------------------------------------------------------------------------
final_results = pd.DataFrame([{
    "Model": final_model_name,
    "Original_CV_RMSE": original_cv_rmse,
    "Tuned_CV_RMSE": tuned_cv_rmse,
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "Mean_Residual": mean_residual,
    "Median_Residual": median_residual,
    "Residual_Std": residual_std,
}])
final_results.to_csv(PROJECT_DIR / "final_evaluation_results.csv", index=False)

final_artifact = {
    "model": final_model,
    "preprocessor": preprocessor,
    "feature_names": feature_names,
    "model_name": final_model_name,
    "best_params": selected_params,
    "original_cv_rmse": original_cv_rmse,
    "tuned_cv_rmse": tuned_cv_rmse,
}
dump(final_artifact, PROJECT_DIR / "final_model.joblib")

print("\n========================================")
print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
print("========================================")
print("Selected model:", final_model_name)
print("Saved model:", PROJECT_DIR / "final_model.joblib")
print("Saved evaluation:", PROJECT_DIR / "final_evaluation_results.csv")
print("Saved importance:", PROJECT_DIR / "feature_importance.csv")
print("Saved residuals:", PROJECT_DIR / "residual_analysis.csv")
print("Generated figures:")
print("- 10_actual_vs_predicted.png")
print("- 11_residual_distribution.png")
print("- 12_residuals_vs_predicted.png")
print("- 13_feature_importance.png")
