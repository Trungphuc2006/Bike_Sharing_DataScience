import pandas as pd
import numpy as np
from pathlib import Path

# 1. LOAD DATASET
matches = list(Path.cwd().rglob("hour.csv"))

if not matches:
    raise FileNotFoundError("Cannot find hour.csv")

csv_path = matches[0]
df = pd.read_csv(csv_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. DISPLAY FIRST FIVE RECORDS
print("\n========== FIRST FIVE RECORDS ==========")
print(df.head().to_string(index=False))

# 3. DATASET INFORMATION
print("\n========== DATASET INFORMATION ==========")
df.info()

# 4. DESCRIPTIVE STATISTICS
print("\n========== DESCRIPTIVE STATISTICS ==========")
print(df.describe().to_string())

# 5. CHECK MISSING VALUES
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 6. CHECK DUPLICATE RECORDS
print("\n========== DUPLICATE RECORDS ==========")
print("Number of duplicates:", df.duplicated().sum())

# 7. DISPLAY COLUMN NAMES
print("\n========== COLUMN NAMES ==========")

for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")
