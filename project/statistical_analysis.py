
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy import stats
from statsmodels.stats.oneway import anova_oneway

sns.set_theme(style="whitegrid")

# ==========================================
# 1. LOAD ORIGINAL DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "hour.csv"
FIGURE_DIR = BASE_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

df["dteday"] = pd.to_datetime(df["dteday"])

# ==========================================
# 2. AGGREGATE DATA BY DATE
# ==========================================

daily = (
    df.groupby("dteday")
    .agg(
        daily_mean_rentals=("cnt", "mean"),
        daily_total_rentals=("cnt", "sum"),
        workingday=("workingday", "first"),
        season=("season", "first"),
        hours_recorded=("cnt", "size")
    )
    .reset_index()
)

print("Number of days:", len(daily))

print("\nRecorded hours per day:")
print(daily["hours_recorded"].value_counts().sort_index())

print("\nSummary of daily records:")
print(daily["hours_recorded"].describe())

# ==========================================
# FILTER INCOMPLETE DAYS
# ==========================================

daily_clean = daily[
    daily["hours_recorded"] >= 20
].copy()

print("Original number of days:", len(daily))
print("Cleaned number of days:", len(daily_clean))

print("\nExcluded days:")
print(
    daily.loc[
        daily["hours_recorded"] < 20,
        ["dteday", "hours_recorded"]
    ].to_string(index=False)
)

print("\nRemaining recorded hours:")
print(
    daily_clean["hours_recorded"]
    .value_counts()
    .sort_index()
)

# ==========================================
# 3. SEPARATE WORKING AND NON-WORKING DAYS
# ==========================================

working_days = daily.loc[
    daily["workingday"] == 1,
    "daily_mean_rentals"
]

non_working_days = daily.loc[
    daily["workingday"] == 0,
    "daily_mean_rentals"
]

print("\nWorking days:")
print("Number of days:", len(working_days))
print("Mean:", working_days.mean())
print("Median:", working_days.median())
print("Standard deviation:", working_days.std())

print("\nNon-working days:")
print("Number of days:", len(non_working_days))
print("Mean:", non_working_days.mean())
print("Median:", non_working_days.median())
print("Standard deviation:", non_working_days.std())


# ==========================================
# 4. WELCH'S INDEPENDENT T-TEST
# ==========================================

alpha = 0.05

t_statistic, p_value = stats.ttest_ind(
    working_days,
    non_working_days,
    equal_var=False
)

mean_difference = (
    working_days.mean() - non_working_days.mean()
)

print("\n========== WELCH'S T-TEST ==========")

print(f"T-statistic: {t_statistic:.4f}")
print(f"P-value: {p_value:.6g}")

print(
    "Mean difference (working - non-working):",
    round(mean_difference, 4)
)

if p_value < alpha:
    print("\nDecision: Reject H0")
    print(
        "There is statistically significant evidence "
        "of a difference in average daily rental demand."
    )
else:
    print("\nDecision: Fail to reject H0")
    print(
        "There is insufficient statistical evidence "
        "of a difference in average daily rental demand."
    )


# ==========================================
# 5. WORKING DAY COMPARISON CHART
# ==========================================

daily["day_type"] = daily["workingday"].map({
    0: "Non-working day",
    1: "Working day"
})

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=daily,
    x="day_type",
    y="daily_mean_rentals",
    order=["Non-working day", "Working day"],
    showfliers=False
)

plt.title("Daily Average Bike Rentals: Working vs Non-working Days")
plt.xlabel("Day Type")
plt.ylabel("Average Hourly Bike Rentals")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "06_workingday_comparison.png",
    dpi=150
)

plt.show()


# ==========================================
# 6. PREPARE SEASONAL GROUPS
# ==========================================

season_map = {
    1: "Winter",
    2: "Spring",
    3: "Summer",
    4: "Fall"
}

daily["season_name"] = daily["season"].map(season_map)

season_order = [
    "Winter",
    "Spring",
    "Summer",
    "Fall"
]

season_groups = [
    daily.loc[
        daily["season_name"] == season,
        "daily_mean_rentals"
    ].dropna().to_numpy()

    for season in season_order
]

print("\nSeasonal daily demand statistics:")

print(
    daily.groupby("season_name")["daily_mean_rentals"]
    .agg(["count", "mean", "median", "std"])
    .reindex(season_order)
    .round(2)
)


# ==========================================
# 7. WELCH'S ONE-WAY ANOVA
# ==========================================

anova_result = anova_oneway(
    season_groups,
    use_var="unequal"
)

print("\n========== WELCH'S ANOVA ==========")

print(
    f"F-statistic: {anova_result.statistic:.4f}"
)

print(
    f"P-value: {anova_result.pvalue:.6g}"
)

if anova_result.pvalue < alpha:
    print("\nDecision: Reject H0")
    print(
        "There is statistically significant evidence "
        "that average rental demand differs across seasons."
    )
else:
    print("\nDecision: Fail to reject H0")
    print(
        "There is insufficient statistical evidence "
        "of seasonal differences in average rental demand."
    )


# ==========================================
# 8. SEASONAL COMPARISON CHART
# ==========================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=daily,
    x="season_name",
    y="daily_mean_rentals",
    order=season_order,
    showfliers=False
)

plt.title("Daily Average Bike Rentals Across Seasons")
plt.xlabel("Season")
plt.ylabel("Average Hourly Bike Rentals")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "07_seasonal_comparison.png",
    dpi=150
)

plt.show()

working_days = daily_clean.loc[
    daily_clean["workingday"] == 1,
    "daily_mean_rentals"
]

non_working_days = daily_clean.loc[
    daily_clean["workingday"] == 0,
    "daily_mean_rentals"
]

t_stat, p_value = stats.ttest_ind(
    working_days,
    non_working_days,
    equal_var=False
)

print("Revised Welch t-test")
print("Working-day mean:", working_days.mean())
print("Non-working-day mean:", non_working_days.mean())
print("Mean difference:", working_days.mean() - non_working_days.mean())
print("T-statistic:", t_stat)
print("P-value:", p_value)

season_map = {
    1: "Winter",
    2: "Spring",
    3: "Summer",
    4: "Fall"
}

daily_clean["season_name"] = (
    daily_clean["season"].map(season_map)
)

season_order = ["Winter", "Spring", "Summer", "Fall"]

season_groups = [
    daily_clean.loc[
        daily_clean["season_name"] == season,
        "daily_mean_rentals"
    ].to_numpy()

    for season in season_order
]

anova_result = anova_oneway(
    season_groups,
    use_var="unequal"
)

print("Revised Welch ANOVA")
print("F-statistic:", anova_result.statistic)
print("P-value:", anova_result.pvalue)