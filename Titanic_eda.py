import pandas as pd
import numpy as np

# 1. Load the Titanic dataset
# Note: Place 'titanic.csv' in the same folder, or use Seaborn's built-in dataset fallback
try:
    df = pd.read_csv("titanic.csv")
    print("Loaded dataset from 'titanic.csv'.")
except FileNotFoundError:
    import seaborn as sns
    df = sns.load_dataset("titanic")
    print("Loaded Titanic dataset via Seaborn fallback.")

print("\n=== 2. BASIC DATAFRAME OPERATIONS ===")
print("\n--- First 5 Rows (head) ---")
print(df.head())

print("\n--- Dataset Info (info) ---")
print(df.info())

print("\n--- Statistical Summary (describe) ---")
print(df.describe(include="all"))

print("\n=== 3. HANDLING MISSING VALUES & DUPLICATES ===")
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Remove duplicate rows if any
before_rows = len(df)
df = df.drop_duplicates().copy()
print(f"\nRemoved {before_rows - len(df)} duplicate rows.")

# Fill missing numeric values with median
num_cols = df.select_dtypes(include=[np.number]).columns
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].median())

# Fill missing categorical values with mode
cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns
for col in cat_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\n=== 4. GROUPING & AGGREGATION ANALYSIS ===")
if "survived" in df.columns and "sex" in df.columns:
    print("\n--- Survival Rate & Average Fare by Gender ---")
    agg_dict = {"survived": "mean"}
    if "fare" in df.columns:
        agg_dict["fare"] = "mean"
    if "age" in df.columns:
        agg_dict["age"] = "mean"
    print(df.groupby("sex", observed=False).agg(agg_dict))

if "survived" in df.columns and "pclass" in df.columns:
    print("\n--- Survival Count & Rate by Passenger Class ---")
    class_summary = df.groupby("pclass", observed=False)["survived"].agg(
        total_passengers="count",
        survivors="sum",
        survival_rate="mean"
    )
    print(class_summary)

if "survived" in df.columns and "sex" in df.columns and "pclass" in df.columns:
    print("\n--- Survival Rate by Gender and Class ---")
    pivot_survival = df.pivot_table(
        values="survived",
        index="sex",
        columns="pclass",
        aggfunc="mean",
        observed=False
    )
    print(pivot_survival)

# Save cleaned dataset
df.to_csv("titanic_cleaned.csv", index=False)
print("\nCleaned dataset saved as 'titanic_cleaned.csv'.")
