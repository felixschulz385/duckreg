import pytest
import pandas as pd


@pytest.fixture
def parquet_path_factory(tmp_path):
    def _write(df: pd.DataFrame, name: str = "data.parquet") -> str:
        path = tmp_path / name
        df.to_parquet(path, index=False)
        return str(path)

    return _write
