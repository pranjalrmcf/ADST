"""Shared pytest fixtures."""
import pytest
from src.core.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def sample_classification_df():
    import pandas as pd
    import numpy as np
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "age":    rng.integers(18, 80, n),
        "income": rng.uniform(20000, 150000, n),
        "gender": rng.choice(["M", "F"], n),
        "target": rng.integers(0, 2, n),
    })


@pytest.fixture
def sample_regression_df():
    import pandas as pd
    import numpy as np
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "size":     rng.uniform(500, 5000, n),
        "bedrooms": rng.integers(1, 6, n),
        "location": rng.choice(["urban", "suburban", "rural"], n),
        "price":    rng.uniform(100000, 1000000, n),
    })
