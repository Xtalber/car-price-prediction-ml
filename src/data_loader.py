"""Data loader for Car Price Prediction (UCI Automobile Dataset)."""
from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    ds = fetch_openml(name="autos", version=1, as_frame=True, parser="auto")
    df = ds.frame.copy()
    target_col = "price" if "price" in df.columns else df.columns[-1]
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    return df, target_col
