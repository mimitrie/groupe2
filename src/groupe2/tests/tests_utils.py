import pandas as pd
import pytest

from utils import DatasetExplorer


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
    return DatasetExplorer(data=sample_df)


# TEST 1 : Initialisation
def test_explorer_initialization(explorer):
    assert isinstance(explorer.data, pd.DataFrame)
    assert explorer.data.shape == (3, 2)


# TEST 2 : Vérification des colonnes
def test_check_columns(explorer):
    assert explorer.check_columns(["Date", "Extent"]) is True


def test_missing_column(explorer):
    with pytest.raises(ValueError):
        explorer.check_columns(["Date", "Temperature"])


# TEST 3 : Gestion des valeurs manquantes
def test_missing_values():
    df = pd.DataFrame({"Extent": [12.5, None, 11.8]})

    explorer = DatasetExplorer(data=df)

    assert explorer.missing_values()["Extent"] == 1


# TEST 4 : Statistiques descriptives
def test_describe(explorer):
    result = explorer.describe()

    assert isinstance(result, pd.DataFrame)
    assert "Extent" in result.columns
    assert "mean" in result.index


# TEST 5 : Gestion d'un DataFrame vide
def test_empty_dataframe():
    df = pd.DataFrame()

    with pytest.raises(ValueError):
        DatasetExplorer(data=df)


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

    assert isinstance(result, pd.Series)
