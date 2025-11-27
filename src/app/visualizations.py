import os

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from .config import FIG_DIR


def advanced_visualizations(df: pd.DataFrame):
    plt.figure(figsize=(6, 4))
    sns.histplot(df["points"], bins=20, kde=True)
    plt.title("Distribuția punctajelor (points)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "hist_points.png"), dpi=150)
    plt.close()

    avg_price_country = (
        df.groupby("country")["price"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
    )

    plt.figure(figsize=(10, 5))
    avg_price_country.plot(kind="bar")
    plt.ylabel("Preț mediu")
    plt.title("Preț mediu pe țară (top 15)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "avg_price_by_country.png"), dpi=150)
    plt.close()

    top_regions = df["region_1"].value_counts().head(10).index
    temp = df[df["region_1"].isin(top_regions)]

    stacked = pd.crosstab(temp["region_1"], temp["category"])
    stacked = stacked.div(stacked.sum(axis=1), axis=0)

    stacked.plot(kind="bar", stacked=True, figsize=(10, 6))
    plt.ylabel("Proporție din vinuri")
    plt.title("Distribuția vinurilor pe categorie și regiune (region_1 – top 10)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "stacked_category_region1.png"), dpi=150)
    plt.close()

    fig = px.scatter(
        df,
        x="price",
        y="points",
        color="category",
        hover_data=["country", "variety", "winery", "title"],
        title="Price vs Points (colorat după category)",
    )
    fig.show()
    fig.write_html(os.path.join(FIG_DIR, "scatter_price_points_category.html"))
