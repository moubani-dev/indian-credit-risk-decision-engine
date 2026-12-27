"""Reusable dataset loading and column standardisation."""

from pathlib import Path
import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)


def to_snake_case(name: str) -> str:
    """Convert source column names into consistent snake_case."""
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value)
    return value.strip("_").lower()


class DataLoader:
    """Load training, testing and data-dictionary CSV files."""

    def __init__(self, train_path: str, test_path: str,
                 dictionary_path: str):
        self.train_path = Path(train_path)
        self.test_path = Path(test_path)
        self.dictionary_path = Path(dictionary_path)

    @staticmethod
    def load_csv(path: Path) -> pd.DataFrame:
        """Load a CSV and report basic dataset diagnostics."""
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        df = pd.read_csv(path, low_memory=False)
        original_columns = list(df.columns)
        normalised = [to_snake_case(c) for c in original_columns]

        if len(normalised) != len(set(normalised)):
            raise ValueError(
                f"Column-name collision after normalisation: {path}"
            )

        df.columns = normalised

        logger.info(
            "Loaded %s | shape=%s | nulls=%d | duplicates=%d | memory=%.2f MB",
            path.name, df.shape, int(df.isna().sum().sum()),
            int(df.duplicated().sum()),
            df.memory_usage(deep=True).sum() / (1024 ** 2)
        )
        return df

    def load_all(self):
        """Return train, test and dictionary datasets."""
        train = self.load_csv(self.train_path)
        test = self.load_csv(self.test_path)
        dictionary = self.load_csv(self.dictionary_path)

        if "loan_default" not in train.columns:
            raise ValueError("Training dataset is missing loan_default.")

        if "loan_default" in test.columns:
            raise ValueError("Test dataset unexpectedly contains target.")

        if set(train.columns) - {"loan_default"} != set(test.columns):
            raise ValueError("Train/test feature columns do not match.")

        return train, test, dictionary
