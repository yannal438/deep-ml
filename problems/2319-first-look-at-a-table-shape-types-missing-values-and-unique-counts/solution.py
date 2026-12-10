import pandas as pd

def first_look(df: pd.DataFrame) -> tuple[tuple[int, int], pd.DataFrame]:
    shape = df.shape
    summary = pd.DataFrame({
        "column": df.columns.tolist(),
        "dtype": df.dtypes.astype(str).tolist(),
        "missing": df.isna().sum().astype(int).tolist(),
        "unique": df.nunique().astype(int).tolist(),
    })
    return (shape, summary)

