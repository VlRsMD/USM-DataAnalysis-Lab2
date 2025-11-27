import pandas as pd
from .config import DATA_PATH


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """
    Load the Excel dataset.
    The first row of the Excel file contains column names, so we read with header=1.
    """
    df = pd.read_excel(path, header=1)

    expected_cols = [
        "country", "description", "designation", "points", "price",
        "province", "region_1", "region_2", "variety", "winery",
        "title", "vintage", "alcohol", "category",
    ]
    missing = set(expected_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    return df