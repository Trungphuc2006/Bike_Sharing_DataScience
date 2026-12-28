
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from joblib import load, dump

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

sns.set_theme(style="whitegrid")

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "project" / "preprocessed_data.joblib"

FIGURE_DIR = BASE_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

data = load(DATA_PATH)

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

feature_names = data["feature_names"]

print("Processed data loaded successfully!")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# ==========================================
# 3. INITIALIZE MACHINE LEARNING MODELS
# ==========================================

models = {
    "Dummy Regressor": DummyRegressor(
        strategy="mean"
    ),

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=15,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

print("\nModels initialized:")

for model_name in models:
    print("-", model_name)

# ==========================================
# 4. TRAIN MODELS
# ==========================================

trained_models = {}

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    trained_models[model_name] = model

    print(f"{model_name} trained successfully!")

print("\nAll models trained successfully!")

# ==========================================
# 5. GENERATE PREDICTIONS
# ==========================================

predictions = {}

for model_name, model in trained_models.items():

    y_pred = model.predict(X_test)

    predictions[model_name] = y_pred

    print(f"{model_name}: predictions generated!")


# ==========================================
# 6. EVALUATE MODELS
# ==========================================

results = []

for model_name, y_pred in predictions.items():

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(
        y_test,
        y_pred
    )

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE"
).reset_index(drop=True)

print("\n========== MODEL EVALUATION ==========")

print(results_df.round(4).to_string(index=False))

# ==========================================
# 7. MODEL PERFORMANCE COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="RMSE"
)

plt.title("RMSE Comparison of Regression Models")
plt.xlabel("Machine Learning Model")
plt.ylabel("RMSE")

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "08_model_comparison.png",
    dpi=150
)

plt.show()

# ==========================================
# 8. ACTUAL VS PREDICTED RENTALS
# ==========================================

model_name = "Random Forest"

y_pred = predictions[model_name]

plt.figure(figsize=(9, 7))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.3
)

# Reference line
min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.title("Actual vs Predicted Bike Rentals - Random Forest")
plt.xlabel("Actual Rentals")
plt.ylabel("Predicted Rentals")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "09_actual_vs_predicted.png",
    dpi=150
)

plt.show()

# ==========================================
# 9. SAVE MODELS AND RESULTS
# ==========================================

OUTPUT_PATH = BASE_DIR / "project" / "model_results.joblib"

model_data = {
    "models": trained_models,
    "predictions": predictions,
    "results": results_df,
    "y_test": y_test,
    "feature_names": feature_names
}

dump(model_data, OUTPUT_PATH)

print("\nModels and evaluation results saved!")
print("Output:", OUTPUT_PATH)

