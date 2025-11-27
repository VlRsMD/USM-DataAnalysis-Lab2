import os
import re

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "Reduced_cleaned_wine_data.xlsx")


@st.cache_data
def load_data():
    df = pd.read_excel(DATA_PATH, header=1)

    df["points"] = pd.to_numeric(df["points"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["alcohol"] = pd.to_numeric(df["alcohol"], errors="coerce")
    df["vintage"] = pd.to_numeric(df["vintage"], errors="coerce")

    df["price_quality_ratio"] = df["points"] / df["price"].replace(0, np.nan)

    for col in ["country", "province", "region_1", "region_2",
                "variety", "winery", "designation", "category",
                "title", "description"]:
        df[col] = df[col].astype(str).str.strip()

    return df


def wordcloud_plot(text_series, max_words=200):
    all_text = " ".join(text_series.astype(str))
    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        max_words=max_words,
    ).generate(all_text)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    return fig


def filter_data(df):
    st.sidebar.header("Filtre")

    countries = ["All"] + sorted(df["country"].unique().tolist())
    selected_country = st.sidebar.selectbox("Țară", countries, index=0)

    categories = ["All"] + sorted(df["category"].unique().tolist())
    selected_category = st.sidebar.selectbox("Categorie", categories, index=0)

    varieties = ["All"] + sorted(df["variety"].unique().tolist())
    selected_variety = st.sidebar.selectbox("Soi (variety)", varieties, index=0)

    min_price, max_price = float(df["price"].min()), float(df["price"].max())
    price_range = st.sidebar.slider(
        "Interval preț (USD)",
        min_value=float(np.floor(min_price)),
        max_value=float(np.ceil(max_price)),
        value=(float(np.floor(min_price)), float(np.ceil(max_price))),
    )

    min_points, max_points = float(df["points"].min()), float(df["points"].max())
    points_range = st.sidebar.slider(
        "Interval punctaj (points)",
        min_value=float(np.floor(min_points)),
        max_value=float(np.ceil(max_points)),
        value=(float(np.floor(min_points)), float(np.ceil(max_points))),
    )

    pq_min, pq_max = float(df["price_quality_ratio"].min()), float(
        df["price_quality_ratio"].max()
    )
    pq_range = st.sidebar.slider(
        "Raport preț/calitate (points / price)",
        min_value=float(np.floor(pq_min)),
        max_value=float(np.ceil(pq_max)),
        value=(float(np.floor(pq_min)), float(np.ceil(pq_max))),
    )

    search_text = st.sidebar.text_input(
        "Căutare în descriere (text search)", value=""
    )

    filtered = df.copy()

    if selected_country != "All":
        filtered = filtered[filtered["country"] == selected_country]

    if selected_category != "All":
        filtered = filtered[filtered["category"] == selected_category]

    if selected_variety != "All":
        filtered = filtered[filtered["variety"] == selected_variety]

    filtered = filtered[
        (filtered["price"] >= price_range[0])
        & (filtered["price"] <= price_range[1])
        & (filtered["points"] >= points_range[0])
        & (filtered["points"] <= points_range[1])
        & (filtered["price_quality_ratio"] >= pq_range[0])
        & (filtered["price_quality_ratio"] <= pq_range[1])
    ]

    if search_text.strip():
        pattern = re.escape(search_text.strip())
        mask = filtered["description"].str.contains(
            pattern, case=False, regex=True, na=False
        )
        filtered = filtered[mask]

    return filtered


def main():
    st.set_page_config(page_title="Wine Lab 2", layout="wide")
    st.title("Analiza și vizualizarea datelor în domeniul vinurilor")

    df = load_data()
    filtered = filter_data(df)

    st.markdown(
        f"**Număr total de vinuri:** {len(df)} &nbsp;&nbsp;|&nbsp;&nbsp; "
        f"**După filtre:** {len(filtered)}"
    )

    st.subheader("Statistici descriptive (după filtre)")
    st.write(
        filtered[["price", "points", "alcohol", "price_quality_ratio"]].describe()
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Distribuția punctajelor (histogramă)")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(filtered["points"], bins=20, kde=True, ax=ax)
        ax.set_xlabel("Points")
        st.pyplot(fig)

    with col2:
        st.markdown("### Preț mediu pe țară (top 10)")
        avg_price_country = (
            filtered.groupby("country")["price"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )
        fig, ax = plt.subplots(figsize=(6, 4))
        avg_price_country.plot(kind="bar", ax=ax)
        ax.set_ylabel("Preț mediu (USD)")
        st.pyplot(fig)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("### Scatter: Price vs Points (colorat după categorie)")
        fig_scatter = px.scatter(
            filtered,
            x="price",
            y="points",
            color="category",
            hover_data=["country", "variety", "winery", "title"],
        )
        st.plotly_chart(fig_scatter, width="stretch")

    with col4:
        st.markdown(
            "### Distribuția vinurilor după categorie și regiuni (stacked bar)"
        )
        top_regions = filtered["region_1"].value_counts().head(8).index
        temp = filtered[filtered["region_1"].isin(top_regions)]
        if len(temp) > 0:
            stacked = pd.crosstab(temp["region_1"], temp["category"])
            stacked = stacked.div(stacked.sum(axis=1), axis=0)
            fig, ax = plt.subplots(figsize=(6, 4))
            stacked.plot(kind="bar", stacked=True, ax=ax)
            ax.set_ylabel("Proporție")
            st.pyplot(fig)
        else:
            st.info("Nu sunt date suficiente pentru a afișa acest grafic.")

    st.subheader("Wordcloud pentru descrieri (după filtre)")
    if len(filtered) > 0:
        fig_wc = wordcloud_plot(filtered["description"])
        st.pyplot(fig_wc)
    else:
        st.info("Nu sunt date pentru wordcloud după filtrele curente.")

    st.subheader("Tabel cu vinurile filtrate")
    show_cols = [
        "country",
        "province",
        "region_1",
        "category",
        "variety",
        "points",
        "price",
        "price_quality_ratio",
        "title",
        "description",
    ]

    df_to_show = filtered[show_cols].reset_index(drop=True).copy()

    for col in df_to_show.select_dtypes(include="object").columns:
        df_to_show[col] = df_to_show[col].astype(str)

    st.dataframe(df_to_show)

if __name__ == "__main__":
    main()
