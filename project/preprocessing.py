from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import pandas as pd
import numpy as np

from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "hour.csv"

df = pd.read_csv(DATA_PATH)

# Convert date to datetime
df["dteday"] = pd.to_datetime(df["dteday"])

# Sort chronologically
df = df.sort_values(
    ["dteday", "hr"]
).reset_index(drop=True)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ==========================================
# 2. VALIDATE DATA
# ==========================================

print("\nMissing values:", df.isnull().sum().sum())

print("Duplicate records:", df.duplicated().sum())

# Verify the target calculation
assert (
    df["casual"] + df["registered"] == df["cnt"]
).all(), "Target calculation does not match!"

print("Target calculation verified!")

# ==========================================
# 3. DEFINE FEATURES AND TARGET
# ==========================================

target = "cnt"

categorical_features = [
    "season",
    "mnth",
    "hr",
    "weekday",
    "weathersit"
]

binary_features = [
    "yr",
    "holiday",
    "workingday"
]

numerical_features = [
    "temp",
    "atemp",
    "hum",
    "windspeed"
]

feature_columns = (
    categorical_features
    + binary_features
    + numerical_features
)

X = df[feature_columns].copy()
y = df[target].copy()

print("\nNumber of input features:", X.shape[1])
print("Target variable:", target)

print("\nInput features:")
print(X.columns.tolist())

# ==========================================
# 4. CHRONOLOGICAL TRAIN/TEST SPLIT
# ==========================================

# Get unique dates
unique_dates = np.sort(df["dteday"].unique())

# Determine the 80% cutoff date
split_index = int(len(unique_dates) * 0.8)

cutoff_date = pd.Timestamp(
    unique_dates[split_index]
)

# Split observations based on dates
train_mask = df["dteday"] < cutoff_date

train_df = df[train_mask].copy()
test_df = df[~train_mask].copy()

# Separate training and testing features
X_train = train_df[feature_columns]
y_train = train_df[target]

X_test = test_df[feature_columns]
y_test = test_df[target]

print("\nTraining observations:", len(X_train))
print("Testing observations:", len(X_test))

print(
    "Training period:",
    train_df["dteday"].min(),
    "to",
    train_df["dteday"].max()
)

print(
    "Testing period:",
    test_df["dteday"].min(),
    "to",
    test_df["dteday"].max()
)

assert train_df["dteday"].max() < test_df["dteday"].min()

print("\nChronological splitting completed!")

# ==========================================
# 5. PREPROCESSING PIPELINE
# ==========================================

# Numerical features
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Binary features
binary_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent"))
])

# Categorical features
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine all transformations
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numerical_transformer,
            numerical_features
        ),
        (
            "binary",
            binary_transformer,
            binary_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)

# ==========================================
# 6. APPLY PREPROCESSING
# ==========================================

# Fit on training data and transform it
X_train_processed = preprocessor.fit_transform(
    X_train
)

# Transform testing data using training parameters
X_test_processed = preprocessor.transform(
    X_test
)

print("\nProcessed training shape:",
      X_train_processed.shape)

print("Processed testing shape:",
      X_test_processed.shape)

print(
    "Number of transformed features:",
    len(preprocessor.get_feature_names_out())
)

# ==========================================
# 7. SAVE PROCESSED DATA
# ==========================================

OUTPUT_PATH = BASE_DIR / "project" / "preprocessed_data.joblib"

processed_data = {
    "preprocessor": preprocessor,
    "X_train": X_train_processed,
    "X_test": X_test_processed,
    "y_train": y_train.to_numpy(),
    "y_test": y_test.to_numpy(),
    "feature_names": preprocessor.get_feature_names_out()
}

dump(processed_data, OUTPUT_PATH)

print("\nProcessed data saved successfully!")
print("Output:", OUTPUT_PATH)