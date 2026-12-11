import pandas as pd
from pathlib import Path
from . import utils


class DatasetExplorer:
    """
    Generic class for loading, cleaning and exploring datasets.

    Attributes:
        filepath: Path to the CSV file.
        data: DataFrame containing the loaded dataset.
    """

    def __init__(
        self,
        filepath: str | Path | None = None,
        df: pd.DataFrame | None = None,
    ) -> None:
        """
        Initialize the explorer.

        Args:
            filepath: CSV file path.
            df: Existing DataFrame.

        Raises:
            ValueError: If neither filepath nor df is provided,
                        or if both are provided.
        """

        if filepath is not None and df is not None:
            raise ValueError("Provide either filepath or df, not both.")

        if filepath is None and df is None:
            raise ValueError("A filepath or a DataFrame is required.")

        self.filepath = Path(filepath) if filepath is not None else None

        self.data = df.copy() if df is not None else pd.DataFrame()

        if self.filepath is not None:
            self.load_data()

    def load_data(self) -> pd.DataFrame:
        """Load the CSV file into a DataFrame."""

        if self.filepath is None:
            raise ValueError("No file path provided.")

        if not self.filepath.exists():
            raise FileNotFoundError(f"File not found: {self.filepath}")

        self.data = pd.read_csv(self.filepath)

        return self.get_data()

    def get_data(self) -> pd.DataFrame:
        """Return a copy of the current dataset."""

        return self.data.copy()

    def prepare_data(
        self,
        date_column: str | None = None,
        remove_duplicates: bool = True,
        drop_na: bool = False,
        columns: list[str] | None = None,
        date_format: str = utils.DEFAULT_DATE_FORMAT,
    ) -> pd.DataFrame:
        """
        Clean and prepare the dataset.

        Args:
            date_column: Optional date column to convert.
            remove_duplicates: Remove duplicate rows.
            drop_na: Remove rows containing missing values.
            columns: Columns used for missing value removal.
            date_format: Expected date format.

        Returns:
            Prepared DataFrame.
        """

        result = utils.clean_data(
            self.data,
            columns=columns,
            remove_duplicates=remove_duplicates,
            drop_na=drop_na,
        )

        if date_column is not None:
            result = utils.convert_to_datetime(
                result,
                date_column,
                date_format,
            )

        self.data = result

        return self.get_data()

    def describe(
        self,
        include: str = "all",
    ) -> pd.DataFrame:
        """Return descriptive statistics."""

        return self.data.describe(include=include)

    def get_statistics(
        self,
        value_column: str,
        group_columns: list[str] | None = None,
        statistics: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate descriptive statistics.

        Args:
            value_column: Numerical column to analyze.
            group_columns: Optional grouping columns.
            statistics: Statistics to calculate.

        Returns:
            Statistics DataFrame.
        """

        return utils.calculate_statistics(
            self.data,
            value_column,
            group_columns,
            statistics,
        )

    def group_data(
        self,
        group_columns: list[str],
        value_column: str | None = None,
        aggregation: str | list[str] = "mean",
    ) -> pd.DataFrame:
        """
        Group data and apply an aggregation.
        """

        if not group_columns:
            raise ValueError("At least one grouping column is required.")

        missing = set(group_columns) - set(self.data.columns)

        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        if value_column is not None:
            if value_column not in self.data.columns:
                raise ValueError(f"Column '{value_column}' not found.")

            if not pd.api.types.is_numeric_dtype(self.data[value_column]):
                raise TypeError(f"Column '{value_column}' must be numeric.")

            result = (
                self.data.groupby(
                    group_columns,
                    dropna=False,
                )[value_column]
                .agg(aggregation)
                .reset_index()
            )

        else:
            result = (
                self.data.groupby(
                    group_columns,
                    dropna=False,
                )
                .agg(aggregation)
                .reset_index()
            )

        return result

    def count_categories(
        self,
        column: str,
        normalize: bool = False,
    ) -> pd.DataFrame:
        """Count the occurrences of each category."""

        return utils.count_categories(
            self.data,
            column,
            normalize,
        )

    def ranking(
        self,
        value_column: str,
        ascending: bool = False,
    ) -> pd.DataFrame:
        """Rank observations according to a numerical column."""

        return utils.calculate_ranking(
            self.data,
            value_column,
            ascending,
        )

    def filter_data(
        self,
        column: str,
        value: object,
    ) -> pd.DataFrame:
        """Filter the dataset according to a column value."""

        if column not in self.data.columns:
            raise ValueError(f"Column '{column}' not found.")

        return self.data.loc[self.data[column] == value].copy()

    def missing_values(self) -> pd.DataFrame:
        """Return missing value counts and percentages."""

        result = pd.DataFrame(
            {
                "missing_count": self.data.isna().sum(),
                "missing_percentage": self.data.isna().mean() * 100,
            }
        )

        return result
