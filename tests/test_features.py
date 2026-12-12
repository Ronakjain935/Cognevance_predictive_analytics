"""Unit tests for leakage-free feature engineering and lag handling."""

import pandas as pd

from src.feature_engineering import (
    FEATURE_COLUMNS,
    build_single_row_features,
    create_features,
)


def _sample_series_df(days: int = 45) -> pd.DataFrame:
    dates = pd.date_range("2017-01-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "store": [1] * days,
            "item": [1] * days,
            "sales": list(range(10, 10 + days)),
        }
    )


def test_create_features_columns_and_warmup_drop() -> None:
    df = _sample_series_df(days=45)
    featured = create_features(df, drop_na_lags=True)

    # First 28 rows dropped as warm-up -> 45 - 28 = 17 rows remain
    assert len(featured) == 17
    for col in FEATURE_COLUMNS:
        assert col in featured.columns
        assert featured[col].isna().sum() == 0


def test_create_features_handles_missing_lags_when_kept() -> None:
    df = _sample_series_df(days=35)
    featured = create_features(df, drop_na_lags=False)

    assert len(featured) == 35
    for col in FEATURE_COLUMNS:
        assert featured[col].isna().sum() == 0


def test_create_features_has_zero_future_data_leakage() -> None:
    df_a = _sample_series_df(days=45)
    df_b = df_a.copy()
    # Mutate sales on the very last day; earlier and current-day features must stay identical
    df_b.loc[df_b.index[-1], "sales"] = 9999

    feat_a = create_features(df_a, drop_na_lags=True)
    feat_b = create_features(df_b, drop_na_lags=True)

    pd.testing.assert_frame_equal(feat_a[FEATURE_COLUMNS], feat_b[FEATURE_COLUMNS])


def test_batch_and_single_row_feature_parity() -> None:
    df = _sample_series_df(days=40)
    feat_df = create_features(df, drop_na_lags=True)
    last_row = feat_df.iloc[-1]

    history_sales = df[df["date"] < last_row["date"]]["sales"].tolist()
    online_row = build_single_row_features(
        target_date=last_row["date"],
        store_id=1,
        item_id=1,
        history_sales=history_sales,
    ).iloc[0]

    for col in FEATURE_COLUMNS:
        assert abs(float(last_row[col]) - float(online_row[col])) < 1e-4


def test_build_single_row_features_short_history_padding() -> None:
    online_df = build_single_row_features(
        target_date="2018-01-01",
        store_id=1,
        item_id=1,
        history_sales=[10.0, 20.0, 30.0],
    )
    assert list(online_df.columns) == FEATURE_COLUMNS
    assert online_df.isna().sum().sum() == 0
    assert online_df.loc[0, "lag_1"] == 30.0
