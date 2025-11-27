import numpy as np
import pandas as pd


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning + creation of price/quality ratio.
    """
    print("Missing values per column:")
    print(df.isna().sum())
    print()

    numeric_cols = ["points", "price", "alcohol", "vintage"]
    categorical_cols = ["country", "province", "region_1", "region_2",
                        "variety", "winery", "designation", "category"]

    for col in numeric_cols:
        if df[col].isna().sum() > 0:
            median = df[col].median()
            df[col] = df[col].fillna(median)

    for col in categorical_cols:
        if df[col].isna().sum() > 0:
            mode = df[col].mode(dropna=True)[0]
            df[col] = df[col].fillna(mode)

    initial_rows = len(df)
    df = df.drop_duplicates()
    print(f"Removed {initial_rows - len(df)} duplicate rows.\n")

    df["points"] = pd.to_numeric(df["points"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["alcohol"] = pd.to_numeric(df["alcohol"], errors="coerce")
    df["vintage"] = pd.to_numeric(df["vintage"], errors="coerce")

    for col in categorical_cols:
        df[col] = df[col].astype(str).str.strip()

    df["price_quality_ratio"] = df["points"] / df["price"].replace(0, np.nan)

    print("Descriptive statistics (numeric variables):")
    print(df[["price", "points", "alcohol", "price_quality_ratio"]].describe())
    print("\nTop 10 countries by number of wines:")
    print(df["country"].value_counts().head(10))
    print("\nTop 10 categories by number of wines:")
    print(df["category"].value_counts().head(10))
    print("\nTop 10 grape varieties:")
    print(df["variety"].value_counts().head(10))

    return df
