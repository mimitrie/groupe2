import pandas as pd
from pathlib import Path

CHEMIN = Path("data")
DEFAULT_DATE_FORMAT = "%Y-%m-%d"
DEFAULT_DUPLICATE_KEEP = "first"


def convert_to_datetime(
    df: pd.DataFrame, date_column: str, date_format: str = DEFAULT_DATE_FORMAT
) -> pd.DataFrame:
    """
    Convert a column into datetime format.

    Args:
        df: Dataset to process.
        date_column: Name of the date column.
        date_format: Expected date format.

    Returns:
        A copy of the DataFrame with converted dates.
    """
    if date_column not in df.columns:
        raise ValueError(f"Column '{date_column}' not found.")

    result = df.copy()

    result[date_column] = pd.to_datetime(
        result[date_column].astype("string").str.strip(),
        format=date_format,
        errors="coerce",
    )

    return result


def clean_data(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    remove_duplicates: bool = True,
    drop_na: bool = False,
) -> pd.DataFrame:
    """
    Clean missing values and duplicate rows.

    Args:
        df: Dataset to clean.
        columns: Columns on which to apply NaN removal.
        remove_duplicates: Whether to remove duplicate rows.
        drop_na: Whether to remove rows containing NaN.

    Returns:
        Cleaned DataFrame.
    """

    result = df.copy()

    if columns is not None:
        missing = set(columns) - set(result.columns)

        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

    if remove_duplicates:
        result = result.drop_duplicates(keep=DEFAULT_DUPLICATE_KEEP)

    if drop_na:
        result = result.dropna(subset=columns)

    return result


def extract_date_components(
    df: pd.DataFrame, date_column: str, date_format: str = DEFAULT_DATE_FORMAT
) -> pd.DataFrame:
    """
    Extract year, month and day from a date column.

    The new columns are named after the original date column.
    """

    if date_column not in df.columns:
        raise ValueError(f"Column '{date_column}' not found.")

    result = df.copy()

    if not pd.api.types.is_datetime64_any_dtype(result[date_column]):
        result = convert_to_datetime(result, date_column, date_format)

    result[f"{date_column}_year"] = result[date_column].dt.year
    result[f"{date_column}_month"] = result[date_column].dt.month
    result[f"{date_column}_day"] = result[date_column].dt.day

    return result


def count_categories(
    df: pd.DataFrame, column: str, normalize: bool = False
) -> pd.DataFrame:
    """
    Count the occurrences of each category.
    """

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")

    return (
        df[column]
        .value_counts(normalize=normalize, dropna=False)
        .rename_axis(column)
        .reset_index(name="frequency")
    )


def calculate_ranking(
    df: pd.DataFrame, value_column: str, ascending: bool = False
) -> pd.DataFrame:
    """
    Rank observations according to a numerical column.
    """

    if value_column not in df.columns:
        raise ValueError(f"Column '{value_column}' not found.")

    result = df.copy()

    result = result.sort_values(by=value_column, ascending=ascending)

    result["Rank"] = result[value_column].rank(method="dense", ascending=ascending)

    return result


def calculate_statistics(
    df: pd.DataFrame,
    value_column: str,
    group_columns: list[str] | None = None,
    statistics: list[str] | None = None,
) -> pd.DataFrame:
    """
    Calculate descriptive statistics on a numerical column.

    Args:
        df: Dataset to analyze.
        value_column: Numerical column to analyze.
        group_columns: Columns used to group the data.
        statistics: Statistics to calculate.

    Returns:
        DataFrame containing the requested statistics.
    """

    if value_column not in df.columns:
        raise ValueError(f"Column '{value_column}' not found.")

    if group_columns is not None:
        missing = set(group_columns) - set(df.columns)

        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

    if statistics is None:
        statistics = ["count", "mean", "median", "min", "max", "std"]

    allowed_statistics = [
        "count",
        "mean",
        "median",
        "min",
        "max",
        "std",
        "var",
        "sum",
        "first",
        "last",
    ]

    invalid = set(statistics) - set(allowed_statistics)

    if invalid:
        raise ValueError(f"Invalid statistics: {sorted(invalid)}")

    if not pd.api.types.is_numeric_dtype(df[value_column]):
        raise TypeError(f"Column '{value_column}' must be numeric.")

    if group_columns:
        return df.groupby(group_columns)[value_column].agg(statistics).reset_index()

    if group_columns:
        return df.groupby(group_columns)[value_column].agg(statistics).reset_index()

    return df[value_column].agg(statistics).to_frame().T
