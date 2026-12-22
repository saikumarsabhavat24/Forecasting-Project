"""Fixed-origin evaluation and a separate full-history forecast."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf
from threadpoolctl import threadpool_limits

# Serialize the process-wide BLAS limit and warnings context on shared servers.
_FIT_LOCK = RLock()
ORDER = (4, 1, 2)
PERIODS = (5, 12, 21)
HORIZONS = (7, 15, 30)
BASELINE = "Last close"


class FitError(ValueError):
    """The model could not yield a reliable fit for these observations."""


@dataclass(frozen=True)
class Projection:
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class Comparison:
    predictions: pd.DataFrame
    scores: pd.DataFrame
    problems: tuple[str, ...]


def predict(train: np.ndarray, steps: int, period: int = 0) -> Projection:
    """Period 0 gives ARIMA. A nonzero period adds one seasonal AR term."""
    if period not in (0, *PERIODS) or steps not in HORIZONS:
        raise ValueError("Unsupported period or horizon.")
    values = np.asarray(train, dtype=float)
    if values.ndim != 1 or values.size < 60 or not np.isfinite(values).all():
        raise FitError("Provide at least 60 finite training values.")
    if np.ptp(values) == 0 or np.ptp(np.diff(values)) == 0:
        raise FitError("This history has no variation in price changes.")
    seasonal = (1, 0, 0, period) if period else (0, 0, 0, 0)
    with (
        _FIT_LOCK,
        threadpool_limits(limits=1, user_api="blas"),
        warnings.catch_warnings(),
    ):
        # Statsmodels can replace unsuitable initial parameter estimates itself.
        warnings.filterwarnings(
            "ignore", message="Non-stationary starting autoregressive.*"
        )
        warnings.filterwarnings("ignore", message="Non-invertible starting MA.*")
        try:
            model = SARIMAX(
                values,
                order=ORDER,
                seasonal_order=seasonal,
                concentrate_scale=True,
                missing="raise",
            )
            result = model.fit(
                disp=False, maxiter=100, low_memory=False, cov_type="none"
            )
            if not result.mle_retvals.get("converged", False):
                raise FitError(
                    "The fit did not converge. Try more history or a different cycle."
                )
            forecast = result.get_forecast(steps=steps)
            mean = np.asarray(forecast.predicted_mean)
            lower, upper = np.asarray(forecast.conf_int(alpha=0.05)).T
        except FitError:
            raise
        except (ValueError, np.linalg.LinAlgError, ArithmeticError, RuntimeError):
            raise FitError(
                "Numerical fit failed. Check the prices or change the cycle."
            ) from None
    if not np.isfinite([mean, lower, upper]).all() or (upper < lower).any():
        raise FitError("The forecast or interval was invalid. Try another model.")
    return Projection(mean, lower, upper)


def errors(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or not actual.size or (actual <= 0).any():
        raise ValueError("Use paired predictions and positive actual prices.")
    delta = predicted - actual
    return {
        "MAE": float(np.mean(np.abs(delta))),
        "RMSE": float(np.sqrt(np.mean(delta**2))),
        "MAPE (%)": float(100 * np.mean(np.abs(delta) / actual)),
    }


def backtest(series: pd.Series, horizon: int, period: int) -> Comparison:
    """Use only the prefix for fitting. No updates during the held-out period."""
    if horizon not in HORIZONS or period not in PERIODS or len(series) - horizon < 60:
        raise ValueError("Invalid split or seasonal period.")
    train, actual = series.iloc[:-horizon], series.iloc[-horizon:]
    results = {
        "Actual": actual.to_numpy(),
        BASELINE: np.repeat(train.iloc[-1], horizon),
    }
    problems = []
    for name, cycle in (("ARIMA", 0), ("SARIMA", period)):
        try:
            results[name] = predict(train.to_numpy(), horizon, cycle).mean
        except FitError as exc:
            problems.append(f"{name} excluded from this backtest. {exc}")
    prices = pd.DataFrame(results, index=actual.index)
    metrics = {
        name: errors(results["Actual"], values)
        for name, values in results.items()
        if name != "Actual"
    }
    scores = pd.DataFrame.from_dict(metrics, orient="index").rename_axis("Model")
    return Comparison(prices, scores.sort_values("MAE", kind="stable"), tuple(problems))


def project(series: pd.Series, horizon: int, period: int) -> pd.DataFrame:
    """Forecast from the latest observation. Weekday dates are only labels."""
    result = predict(series.to_numpy(), horizon, period)
    dates = pd.bdate_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon)
    return pd.DataFrame(
        {
            "Step": np.arange(1, horizon + 1),
            "Estimated date": dates,
            "Forecast": result.mean,
            "Lower 95%": result.lower,
            "Upper 95%": result.upper,
        }
    )


def diagnostics(training: pd.Series) -> tuple[dict, pd.DataFrame]:
    """Exploratory tests on the same training prefix used by the backtest."""
    values = training.to_numpy()
    changes = np.diff(values)
    if np.ptp(changes) == 0:
        raise FitError("Diagnostics require variation in daily changes.")
    with _FIT_LOCK, threadpool_limits(limits=1, user_api="blas"):
        try:
            tests = {
                "Closing price": adfuller(values, autolag="AIC")[1],
                "First difference": adfuller(changes, autolag="AIC")[1],
            }
            lags = pd.DataFrame(
                {
                    "ACF": acf(changes, nlags=20, fft=True)[1:],
                    "PACF": pacf(changes, nlags=20, method="ywm")[1:],
                },
                index=pd.RangeIndex(1, 21, name="Lag"),
            )
            if (
                not np.isfinite(lags.to_numpy()).all()
                or not np.isfinite(list(tests.values())).all()
            ):
                raise FitError("Diagnostics unavailable for this series.")
        except (ValueError, np.linalg.LinAlgError, ArithmeticError):
            raise FitError("Diagnostics unavailable for this series.") from None
    return tests, lags
