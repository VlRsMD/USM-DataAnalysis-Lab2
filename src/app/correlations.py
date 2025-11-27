import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .config import FIG_DIR

def numeric_correlations(df: pd.DataFrame):
    print("\nCorelații numerice (price, points, alcohol, price_quality_ratio):")
    corr = df[["price", "points", "alcohol", "price_quality_ratio"]].corr()
    print(corr)

    plt.figure(figsize=(6, 4))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Heatmap – corelații variabile numerice")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "numeric_corr_heatmap.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x="price", y="points", alpha=0.4)
    plt.title("Price vs Points")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "scatter_price_points.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df, x="alcohol", y="points", alpha=0.4)
    plt.title("Alcohol vs Points")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "scatter_alcohol_points.png"), dpi=150)
    plt.close()


def categorical_correlations(df: pd.DataFrame):
    print("\nPrețuri medii / punctaje medii pe region_1 (top 15):")
    region_stats = (
        df.groupby("region_1")[["price", "points"]]
        .mean()
        .sort_values("price", ascending=False)
        .head(15)
    )
    print(region_stats)

    plt.figure(figsize=(10, 5))
    region_stats["price"].sort_values(ascending=False).plot(kind="bar")
    plt.ylabel("Preț mediu")
    plt.title("Preț mediu pe region_1 (top 15)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "avg_price_by_region1.png"), dpi=150)
    plt.close()

    print("\nVarietăți – preț și punctaj mediu (top 15 după număr de vinuri):")
    top_varieties = df["variety"].value_counts().head(15).index
    variety_stats = (
        df[df["variety"].isin(top_varieties)]
        .groupby("variety")[["price", "points"]]
        .mean()
        .sort_values("price", ascending=False)
    )
    print(variety_stats)

    plt.figure(figsize=(10, 5))
    variety_stats["price"].plot(kind="bar")
    plt.ylabel("Preț mediu")
    plt.title("Preț mediu pe varietate (top 15)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "avg_price_by_variety.png"), dpi=150)
    plt.close()
