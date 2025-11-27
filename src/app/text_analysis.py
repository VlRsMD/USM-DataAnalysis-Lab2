import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk

from .config import FIG_DIR


def ensure_nltk_resources():
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")


def clean_description(text: str, stop_words) -> str:
    """
    Lowercase, keep only letters, split by regex instead of nltk.word_tokenize.
    """
    text = text.lower()
    tokens = re.findall(r"[a-zA-Z]+", text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return " ".join(tokens)


def text_analysis(df: pd.DataFrame):
    ensure_nltk_resources()
    from nltk.corpus import stopwords

    stop_words = set(stopwords.words("english"))
    stop_words.update({"wine", "flavors", "aromas", "notes"})

    print("\nCleaning descriptions for text analysis...")
    df["description_clean"] = df["description"].apply(
        lambda x: clean_description(str(x), stop_words)
    )

    df["desc_length"] = df["description_clean"].str.split().apply(len)
    mean_length = df["desc_length"].mean()
    print(f"Lungimea medie a descrierii (nr. cuvinte): {mean_length:.2f}")

    all_tokens = " ".join(df["description_clean"]).split()
    counter = Counter(all_tokens)
    top_words = counter.most_common(50)

    print("\nCele mai frecvente 20 cuvinte în descrieri:")
    for w, f in top_words[:20]:
        print(f"{w}: {f}")

    print("\nGenerăm wordcloud...")
    text_for_wc = " ".join(df["description_clean"])

    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color="white",
        max_words=200
    ).generate(text_for_wc)

    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "wordcloud_description.png"), dpi=150)
    plt.close()

    print("\nAnaliză de corelare a cuvintelor frecvente cu price/points...")

    top_word_list = [w for w, _ in top_words[:30]]
    for w in top_word_list:
        df[f"has_{w}"] = df["description_clean"].str.contains(rf"\b{w}\b").astype(int)

    word_cols = [f"has_{w}" for w in top_word_list]
    corr_with_points = df[word_cols + ["points"]].corr()["points"].drop("points")
    corr_with_price = df[word_cols + ["price"]].corr()["price"].drop("price")

    word_corr_df = pd.DataFrame({
        "word": top_word_list,
        "corr_points": [corr_with_points.get(f"has_{w}", np.nan) for w in top_word_list],
        "corr_price": [corr_with_price.get(f"has_{w}", np.nan) for w in top_word_list],
    }).sort_values("corr_points", ascending=False)

    print("\nTop 10 cuvinte corelate pozitiv cu points:")
    print(word_corr_df.head(10))

    print("\nTop 10 cuvinte corelate negativ cu points:")
    print(word_corr_df.tail(10))

    print("\nAnaliză simplă: cuvinte frecvente vs soiuri (top varieties per cuvânt).")
    top_varieties = df["variety"].value_counts().head(15).index
    word_variety_matrix = pd.DataFrame(index=top_varieties, columns=top_word_list)

    for w in top_word_list:
        has_word = df["description_clean"].str.contains(rf"\b{w}\b")
        temp = df.loc[has_word, "variety"].value_counts(normalize=True)
        for v in top_varieties:
            word_variety_matrix.loc[v, w] = temp.get(v, 0.0)

    word_variety_matrix = word_variety_matrix.astype(float)

    plt.figure(figsize=(14, 6))
    sns.heatmap(word_variety_matrix, cmap="viridis")
    plt.title("Distribuția soiurilor pentru cuvintele frecvente (proporție)")
    plt.xlabel("Cuvinte")
    plt.ylabel("Varietăți de struguri (top 15)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "word_variety_heatmap.png"), dpi=150)
    plt.close()

    return df, word_corr_df
