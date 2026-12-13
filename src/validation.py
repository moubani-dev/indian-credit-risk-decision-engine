
"""Reusable chronological validation utilities."""

import numpy as np
import pandas as pd


def out_of_time_split(dates, cutoff="2018-10-01"):
    """
    Return positional indices for chronological development and
    out-of-time validation datasets.

    Records before cutoff belong to development.
    Records on or after cutoff belong to validation.
    """
    date_series = pd.Series(dates).reset_index(drop=True)
    date_series = pd.to_datetime(date_series, errors="coerce")

    if date_series.isna().any():
        raise ValueError(
            f"Date column contains {date_series.isna().sum()} "
            "missing or invalid values."
        )

    cutoff_date = pd.Timestamp(cutoff)

    development_mask = date_series < cutoff_date
    validation_mask = date_series >= cutoff_date

    if not development_mask.any() or not validation_mask.any():
        raise ValueError("Development or validation partition is empty.")

    development_dates = date_series[development_mask]
    validation_dates = date_series[validation_mask]

    if development_dates.max() >= validation_dates.min():
        raise ValueError("Chronological separation failed.")

    return (
        np.flatnonzero(development_mask.to_numpy()),
        np.flatnonzero(validation_mask.to_numpy()),
    )
