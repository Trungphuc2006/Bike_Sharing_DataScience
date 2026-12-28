
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# Set visualization style
sns.set_theme(style="whitegrid")

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "hour.csv"
FIGURE_DIR = BASE_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

# Convert date column
df["dteday"] = pd.to_datetime(df["dteday"])

# Map season codes to names
season_map = {
    1: "Winter",
    2: "Spring",
    3: "Summer",
    4: "Fall"
}

df["season_name"] = df["season"].map(season_map)

# Map weather condition codes
weather_map = {
    1: "Clear / Partly cloudy",
    2: "Mist / Cloudy",
    3: "Light rain / Snow",
    4: "Heavy rain / Snow + fog"
}

df["weather_name"] = df["weathersit"].map(weather_map)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Date conversion:", df["dteday"].dtype)


# ==========================================
# VISUALIZATION 1: RENTAL DEMAND DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="cnt",
    bins=40,
    kde=True
)

plt.axvline(
    df["cnt"].mean(),
    linestyle="--",
    label=f'Mean: {df["cnt"].mean():.2f}'
)

plt.axvline(
    df["cnt"].median(),
    linestyle=":",
    label=f'Median: {df["cnt"].median():.2f}'
)

plt.title("Distribution of Hourly Bike Rentals")
plt.xlabel("Number of Bike Rentals")
plt.ylabel("Frequency")

plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "01_rental_distribution.png",
    dpi=150
)

plt.show()


# ==========================================
# VISUALIZATION 2: HOURLY RENTAL DEMAND
# ==========================================

hourly_demand = (
    df.groupby("hr")["cnt"]
    .mean()
    .reset_index()
)

plt.figure(figsize=(12, 6))

sns.lineplot(
    data=hourly_demand,
    x="hr",
    y="cnt",
    marker="o"
)

plt.title("Average Bike Rentals by Hour")
plt.xlabel("Hour of the Day")
plt.ylabel("Average Number of Rentals")

plt.xticks(range(0, 24))
plt.grid(True)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "02_hourly_demand.png",
    dpi=150
)

plt.show()

# Print hourly statistics
print("\nAverage rental demand by hour:")
print(hourly_demand.to_string(index=False))


# ==========================================
# VISUALIZATION 3: SEASONAL RENTAL DEMAND
# ==========================================

season_order = [
    "Winter",
    "Spring",
    "Summer",
    "Fall"
]

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="season_name",
    y="cnt",
    order=season_order,
    showfliers=False
)

plt.title("Bike Rental Demand Across Seasons")
plt.xlabel("Season")
plt.ylabel("Number of Bike Rentals")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "03_seasonal_demand.png",
    dpi=150
)

plt.show()

# Seasonal statistical summary
season_summary = (
    df.groupby("season_name")["cnt"]
    .agg(["count", "mean", "median", "std"])
    .reindex(season_order)
    .round(2)
)

print("\nSeasonal rental statistics:")
print(season_summary)


# ==========================================
# VISUALIZATION 4: CORRELATION HEATMAP
# ==========================================

weather_features = [
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "cnt"
]

correlation_matrix = df[weather_features].corr(
    method="pearson"
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    vmin=-1,
    vmax=1
)

plt.title("Correlation Between Weather Variables and Bike Rentals")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "04_correlation_heatmap.png",
    dpi=150
)

plt.show()

print("\nCorrelation with rental demand:")
print(
    correlation_matrix["cnt"]
    .sort_values(ascending=False)
    .round(3)
)


# ==========================================
# VISUALIZATION 5: WEATHER CONDITIONS
# ==========================================

weather_order = [
    weather_map[i] for i in range(1, 5)
]

plt.figure(figsize=(12, 6))

sns.boxplot(
    data=df,
    x="weather_name",
    y="cnt",
    order=weather_order,
    showfliers=False
)

plt.title("Bike Rental Demand by Weather Condition")
plt.xlabel("Weather Condition")
plt.ylabel("Number of Bike Rentals")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "05_weather_demand.png",
    dpi=150
)

plt.show()

# Weather statistical summary
weather_summary = (
    df.groupby("weather_name")["cnt"]
    .agg(["count", "mean", "median", "std"])
    .round(2)
)

print("\nWeather rental statistics:")
print(weather_summary)
