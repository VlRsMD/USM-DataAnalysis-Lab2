from app.config import DATA_PATH
from app.data import load_data
from app.preprocessing import preprocess_data
from app.text_analysis import text_analysis
from app.correlations import numeric_correlations, categorical_correlations
from app.visualizations import advanced_visualizations


def main():
    print(f"Citesc datele din: {DATA_PATH}")
    df = load_data(DATA_PATH)
    df = preprocess_data(df)

    df, word_corr_df = text_analysis(df)

    numeric_correlations(df)
    categorical_correlations(df)

    advanced_visualizations(df)

    print("\nAnaliza s-a terminat. Graficele au fost salvate în folderul 'figures/'.")
    print("Pentru interactivitate suplimentară, folosește aplicația Streamlit.")


if __name__ == "__main__":
    main()
