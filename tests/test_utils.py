import pandas as pd
import pytest

from groupe2.utils import (
    convert_to_datetime,
    clean_data,
    extract_date_components,
    count_categories,
    calculate_ranking,
    calculate_statistics,
)
from groupe2.dataset_explorer import DatasetExplorer


@pytest.fixture
def sample_df():
    """Create a small dataset for testing."""
    return pd.DataFrame(
        {
            "Date": ["2020-01-01", "2020-02-01", "2020-03-01"],
            "Extent": [12.5, 13.2, 11.8],
        }
    )


@pytest.fixture
def explorer(sample_df):
    """Create a DatasetExplorer instance."""
    return DatasetExplorer(df=sample_df)


# TEST 1 : Initialisation
def test_explorer_initialization(explorer):
    assert isinstance(explorer.data, pd.DataFrame)
    assert explorer.data.shape == (3, 2)


# TEST 2 : Vérification des colonnes
# Vérification des colonnes
def test_check_columns(explorer):
    assert "Date" in explorer.data.columns
    assert "Extent" in explorer.data.columns


def test_missing_column(explorer):
    with pytest.raises(ValueError, match="Column 'Temperature' not found"):
        explorer.filter_data("Temperature", 10)


# TEST 3 : Gestion des valeurs manquantes
def test_missing_values():
    df = pd.DataFrame({"Extent": [12.5, None, 11.8]})

    explorer = DatasetExplorer(df=df)

    result = explorer.missing_values()

    assert result.loc["Extent", "missing_count"] == 1
    assert result.loc["Extent", "missing_percentage"] == pytest.approx(100 / 3)


# TEST 4 : Statistiques descriptives
def test_describe(explorer):
    result = explorer.describe()

    assert isinstance(result, pd.DataFrame)
    assert "Extent" in result.columns
    assert "mean" in result.index


# TEST 5 : Gestion d'un DataFrame vide
def test_empty_dataframe():
    df = pd.DataFrame()

    explorer = DatasetExplorer(df=df)

    assert explorer.data.empty


# TEST 6 : Chargement depuis un CSV
def test_load_csv(tmp_path):
    df = pd.DataFrame({"Extent": [12.5, 13.2]})

    file_path = tmp_path / "test.csv"
    df.to_csv(file_path, index=False)

    explorer = DatasetExplorer(filepath=file_path)

    assert explorer.data.shape == (2, 1)


# TEST 7 : Vérification du type de retour
def test_missing_values_type(explorer):
    result = explorer.missing_values()

    assert isinstance(result, pd.DataFrame)
    assert "missing_count" in result.columns
    assert "missing_percentage" in result.columns


# =========================
# convert_to_datetime
# =========================


def test_convert_to_datetime():
    df = pd.DataFrame({"date": ["2024-01-15", "2024-02-20"]})

    result = convert_to_datetime(df, "date")

    assert pd.api.types.is_datetime64_any_dtype(result["date"])
    assert result["date"].iloc[0] == pd.Timestamp("2024-01-15")


def test_convert_to_datetime_invalid_dates():
    df = pd.DataFrame({"date": ["2024-01-15", "invalid"]})

    result = convert_to_datetime(df, "date")

    assert pd.isna(result["date"].iloc[1])


def test_convert_to_datetime_with_spaces():
    df = pd.DataFrame({"date": [" 2024-01-15 "]})

    result = convert_to_datetime(df, "date")

    assert result["date"].iloc[0] == pd.Timestamp("2024-01-15")


def test_convert_to_datetime_custom_format():
    df = pd.DataFrame({"date": ["15/01/2024"]})

    result = convert_to_datetime(df, "date", "%d/%m/%Y")

    assert result["date"].iloc[0] == pd.Timestamp("2024-01-15")


def test_convert_to_datetime_missing_column():
    df = pd.DataFrame({"other": [1, 2]})

    with pytest.raises(ValueError, match="Column 'date' not found"):
        convert_to_datetime(df, "date")


def test_convert_to_datetime_does_not_modify_original():
    df = pd.DataFrame({"date": ["2024-01-15"]})

    convert_to_datetime(df, "date")

    assert df["date"].iloc[0] == "2024-01-15"


# =========================
# clean_data
# =========================


def test_clean_data_remove_duplicates():
    df = pd.DataFrame({"value": [1, 2, 2, 3]})

    result = clean_data(df)

    assert len(result) == 3
    assert result["value"].tolist() == [1, 2, 3]


def test_clean_data_keep_first_duplicate():
    df = pd.DataFrame(
        {
            "id": [1, 1, 2],
            "value": ["first", "first", "second"],
        }
    )

    result = clean_data(df)

    assert len(result) == 2
    assert result.iloc[0]["value"] == "first"
    assert result["id"].tolist() == [1, 2]


def test_clean_data_without_duplicates_removal():
    df = pd.DataFrame({"value": [1, 1, 2]})

    result = clean_data(df, remove_duplicates=False)

    assert len(result) == 3


def test_clean_data_drop_na():
    df = pd.DataFrame(
        {
            "A": [1, None, 3],
            "B": [10, 20, None],
        }
    )

    result = clean_data(df, drop_na=True)

    assert len(result) == 1
    assert result.iloc[0]["A"] == 1


def test_clean_data_drop_na_specific_columns():
    df = pd.DataFrame(
        {
            "A": [1, None, 3],
            "B": [None, 20, 30],
        }
    )

    result = clean_data(df, columns=["A"], drop_na=True)

    assert len(result) == 2
    assert result["A"].notna().all()


def test_clean_data_missing_columns():
    df = pd.DataFrame({"A": [1, 2]})

    with pytest.raises(ValueError, match="Missing columns"):
        clean_data(df, columns=["B"])


def test_clean_data_does_not_modify_original():
    df = pd.DataFrame({"A": [1, 1]})

    clean_data(df)

    assert len(df) == 2


# =========================
# extract_date_components
# =========================


def test_extract_date_components():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-05-17"])})

    result = extract_date_components(df, "date")

    assert result["date_year"].iloc[0] == 2024
    assert result["date_month"].iloc[0] == 5
    assert result["date_day"].iloc[0] == 17


def test_extract_date_components_string_dates():
    df = pd.DataFrame({"date": ["2023-12-25"]})

    result = extract_date_components(df, "date")

    assert result["date_year"].iloc[0] == 2023
    assert result["date_month"].iloc[0] == 12
    assert result["date_day"].iloc[0] == 25


def test_extract_date_components_invalid_date():
    df = pd.DataFrame({"date": ["invalid"]})

    result = extract_date_components(df, "date")

    assert pd.isna(result["date_year"].iloc[0])
    assert pd.isna(result["date_month"].iloc[0])
    assert pd.isna(result["date_day"].iloc[0])


def test_extract_date_components_missing_column():
    df = pd.DataFrame({"other": [1]})

    with pytest.raises(ValueError, match="Column 'date' not found"):
        extract_date_components(df, "date")


# =========================
# count_categories
# =========================


def test_count_categories():
    df = pd.DataFrame({"category": ["A", "B", "A", "C", "A"]})

    result = count_categories(df, "category")

    expected = {
        "A": 3,
        "B": 1,
        "C": 1,
    }

    assert dict(zip(result["category"], result["frequency"])) == expected


def test_count_categories_normalized():
    df = pd.DataFrame({"category": ["A", "A", "B", "B"]})

    result = count_categories(df, "category", normalize=True)

    frequencies = dict(zip(result["category"], result["frequency"]))

    assert frequencies["A"] == 0.5
    assert frequencies["B"] == 0.5


def test_count_categories_with_nan():
    df = pd.DataFrame({"category": ["A", "B", None, "A"]})

    result = count_categories(df, "category")

    assert result["frequency"].sum() == 4
    assert result["frequency"].iloc[0] == 2


def test_count_categories_missing_column():
    df = pd.DataFrame({"other": [1, 2]})

    with pytest.raises(ValueError, match="Column 'category' not found"):
        count_categories(df, "category")


# =========================
# calculate_ranking
# =========================


def test_calculate_ranking_descending():
    df = pd.DataFrame(
        {
            "name": ["A", "B", "C"],
            "score": [10, 30, 20],
        }
    )

    result = calculate_ranking(df, "score")

    assert result["score"].tolist() == [30, 20, 10]
    assert result["Rank"].tolist() == [1.0, 2.0, 3.0]


def test_calculate_ranking_ascending():
    df = pd.DataFrame({"score": [30, 10, 20]})

    result = calculate_ranking(df, "score", ascending=True)

    assert result["score"].tolist() == [10, 20, 30]
    assert result["Rank"].tolist() == [1.0, 2.0, 3.0]


def test_calculate_ranking_dense_rank():
    df = pd.DataFrame({"score": [100, 80, 80, 50]})

    result = calculate_ranking(df, "score")

    assert result["Rank"].tolist() == [1.0, 2.0, 2.0, 3.0]


def test_calculate_ranking_missing_column():
    df = pd.DataFrame({"other": [1, 2]})

    with pytest.raises(ValueError, match="Column 'score' not found"):
        calculate_ranking(df, "score")


def test_calculate_ranking_does_not_modify_original():
    df = pd.DataFrame({"score": [10, 30, 20]})

    calculate_ranking(df, "score")

    assert df["score"].tolist() == [10, 30, 20]


# =========================
# calculate_statistics
# =========================


def test_calculate_statistics_default():
    df = pd.DataFrame({"value": [10, 20, 30]})

    result = calculate_statistics(df, "value")

    assert result.loc[0, "count"] == 3
    assert result.loc[0, "mean"] == 20
    assert result.loc[0, "median"] == 20
    assert result.loc[0, "min"] == 10
    assert result.loc[0, "max"] == 30


def test_calculate_statistics_custom():
    df = pd.DataFrame({"value": [10, 20, 30]})

    result = calculate_statistics(
        df,
        "value",
        statistics=["sum", "mean", "max"],
    )

    assert result.loc[0, "sum"] == 60
    assert result.loc[0, "mean"] == 20
    assert result.loc[0, "max"] == 30


def test_calculate_statistics_grouped():
    df = pd.DataFrame(
        {
            "category": ["A", "A", "B", "B"],
            "value": [10, 20, 30, 40],
        }
    )

    result = calculate_statistics(
        df,
        "value",
        group_columns=["category"],
        statistics=["mean", "sum"],
    )

    assert result.loc[0, "category"] == "A"
    assert result.loc[0, "mean"] == 15
    assert result.loc[1, "category"] == "B"
    assert result.loc[1, "mean"] == 35


def test_calculate_statistics_missing_value_column():
    df = pd.DataFrame({"other": [1, 2]})

    with pytest.raises(ValueError, match="Column 'value' not found"):
        calculate_statistics(df, "value")


def test_calculate_statistics_missing_group_column():
    df = pd.DataFrame({"value": [1, 2]})

    with pytest.raises(ValueError, match="Missing columns"):
        calculate_statistics(df, "value", group_columns=["category"])


def test_calculate_statistics_invalid_statistic():
    df = pd.DataFrame({"value": [1, 2]})

    with pytest.raises(ValueError, match="Invalid statistics"):
        calculate_statistics(df, "value", statistics=["invalid"])


def test_calculate_statistics_non_numeric_column():
    df = pd.DataFrame({"value": ["A", "B", "C"]})

    with pytest.raises(TypeError, match="must be numeric"):
        calculate_statistics(df, "value")


def test_calculate_statistics_all_statistics():
    df = pd.DataFrame({"value": [10, 20, 30]})

    stats = [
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

    result = calculate_statistics(df, "value", statistics=stats)

    assert result.loc[0, "count"] == 3
    assert result.loc[0, "sum"] == 60
    assert result.loc[0, "first"] == 10
    assert result.loc[0, "last"] == 30
