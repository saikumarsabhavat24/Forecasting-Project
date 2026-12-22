from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from stockvision.data import SAMPLE, read_csv
from stockvision.model import (
    BASELINE,
    FitError,
    Projection,
    backtest,
    diagnostics,
    errors,
    predict,
    project,
)


@pytest.fixture(scope="module")
def history():
    return read_csv(SAMPLE.read_bytes())


def test_metrics():
    scores = errors(np.array([10.0, 20.0]), np.array([9.0, 23.0]))
    assert scores["MAE"] == 2
    assert scores["RMSE"] == pytest.approx(np.sqrt(5))
    assert scores["MAPE (%)"] == pytest.approx(12.5)


def test_held_out_prices_never_enter_fit(history):
    cutoff = len(history) - 30
    values = np.full(30, 1000.0)
    with patch(
        "stockvision.model.predict",
        return_value=Projection(values, values - 1, values + 1),
    ) as mocked:
        result = backtest(history, 30, 12)
    assert mocked.call_count == 2
    for call, cycle in zip(mocked.call_args_list, [0, 12]):
        np.testing.assert_equal(call.args[0], history.iloc[:cutoff].to_numpy())
        assert call.args[1:] == (30, cycle)
    assert (result.predictions[BASELINE] == history.iloc[cutoff - 1]).all()
    pd.testing.assert_index_equal(result.predictions.index, history.index[cutoff:])
    np.testing.assert_equal(
        result.predictions["Actual"].to_numpy(), history.iloc[cutoff:].to_numpy()
    )


def test_default_backtest_real_data(history):
    result = backtest(history, 30, 12)
    assert not result.problems
    assert set(result.scores.index) == {"ARIMA", "SARIMA", BASELINE}
    assert result.scores.loc[BASELINE, "MAPE (%)"] == pytest.approx(3.87338, abs=0.0001)
    assert np.isfinite(result.scores.to_numpy()).all()


@pytest.mark.parametrize("cycle,horizon", [(0, 7), (5, 15), (12, 30), (21, 7)])
def test_finite_prediction_intervals_and_dates(history, cycle, horizon):
    df = project(history, horizon, cycle)
    assert len(df) == horizon
    assert np.isfinite(df[["Forecast", "Lower 95%", "Upper 95%"]].to_numpy()).all()
    assert (df["Lower 95%"] < df["Forecast"]).all()
    assert (df["Forecast"] < df["Upper 95%"]).all()
    assert df["Estimated date"].min() > history.index[-1]
    assert df["Estimated date"].dt.dayofweek.max() < 5
    assert list(df["Step"]) == list(range(1, horizon + 1))


def test_flat_history_preserves_baseline(history):
    series = history * 0 + 10
    result = backtest(series, 30, 12)
    assert len(result.problems) == 2
    assert result.scores.index.tolist() == [BASELINE]
    assert result.scores.iloc[0].sum() == 0
    with pytest.raises(FitError):
        project(series, 7, 0)


def test_nonconvergence_is_visible(history):
    with patch("stockvision.model.SARIMAX") as mock:
        mock.return_value.fit.return_value.mle_retvals = {"converged": False}
        with pytest.raises(FitError, match="converge"):
            predict(history.to_numpy(), 15, 12)


def test_diagnostics_return_20_lags(history):
    tests, lags = diagnostics(history.iloc[:-30])
    assert all(0 <= p <= 1 for p in tests.values())
    assert lags.shape == (20, 2)
