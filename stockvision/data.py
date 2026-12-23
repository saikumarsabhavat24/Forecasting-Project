"""Validate and normalize daily close data before any fitting."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

SAMPLE = Path(__file__).resolve().parents[1] / "TATAMOTORS.NS.csv"
MIN_ROWS, MAX_ROWS = 90, 2500
MAX_BYTES = 5 * 1024**2


class DataError(ValueError):
    """A user-correctable input or provider error."""


def clean(rows: pd.DataFrame) -> pd.Series:
    if rows.empty:
        raise DataError("No price rows were found.")
    raw_dates = rows["Date"].astype(str).str.strip()
    dates = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    if dates.isna().any() or not raw_dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise DataError("Use a valid YYYY-MM-DD date on every row.")
    if dates.max() > pd.Timestamp.today().normalize():
        raise DataError(
            "The history contains a future date. Upload observed prices only."
        )
    close = pd.to_numeric(rows["Close"], errors="coerce").astype(float)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise DataError(
            "Every Close must be a positive, finite number without currency symbols."
        )
    series = pd.Series(
        close.to_numpy(), index=pd.DatetimeIndex(dates, name="Date"), name="Close"
    )
    if series.index.has_duplicates:
        raise DataError("Duplicate dates found. Keep exactly one close per date.")
    if not MIN_ROWS <= len(series) <= MAX_ROWS:
        raise DataError(f"Use {MIN_ROWS} to {MAX_ROWS:,} daily closes for one stock.")
    return series.sort_index()


def read_csv(raw: bytes) -> pd.Series:
    """Read the two named fields. Reject malformed records instead of guessing."""
    if len(raw) > MAX_BYTES:
        raise DataError("Upload a CSV of at most 5 MB.")
    try:
        rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = [v.strip().casefold() for v in next(rows, [])]
        if header.count("date") != 1 or header.count("close") != 1:
            raise DataError(
                "Include one Date and one Close column, separated by commas."
            )
        date, close = header.index("date"), header.index("close")
        values = []
        for row in rows:
            if not row:
                continue
            if len(row) != len(header):
                raise DataError(
                    f"Check the number of columns on CSV line {rows.line_num}."
                )
            values.append((row[date].strip(), row[close].strip()))
            if len(values) > MAX_ROWS:
                raise DataError(
                    f"Upload at most {MAX_ROWS:,} rows. Trim older rows first."
                )
    except (UnicodeDecodeError, csv.Error):
        raise DataError("Use a UTF-8, comma-separated CSV file.") from None
    return clean(pd.DataFrame(values, columns=["Date", "Close"]))


def valid_symbol(symbol: str) -> str:
    symbol = symbol.upper().strip()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,23}", symbol):
        raise DataError("Enter a ticker such as IBM or RELIANCE.BSE.")
    return symbol


def fetch_daily(symbol: str, key: str) -> pd.Series:
    """Fetch unadjusted daily closes. Never show a request URL or API error payload."""
    symbol = valid_symbol(symbol)
    if not key.strip():
        raise DataError(
            "The server needs an Alpha Vantage key. You can use a CSV instead."
        )
    try:
        response = requests.get(
            "https://www.alphavantage.co/query",
            params={
                "function": "TIME_SERIES_DAILY",
                "symbol": symbol,
                "apikey": key.strip(),
            },
            timeout=(4, 12),
            allow_redirects=False,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        raise DataError(
            "The data provider could not be reached. Retry later or upload a CSV."
        ) from None
    if isinstance(payload, dict) and ("Note" in payload or "Information" in payload):
        raise DataError(
            "The provider declined this request. Check the API plan and quota."
        )
    try:
        records = payload["Time Series (Daily)"]
        data = [(date, row["4. close"]) for date, row in records.items()]
    except (AttributeError, KeyError, TypeError):
        raise DataError(
            "No daily prices returned. Check the ticker and server API key."
        ) from None
    return clean(pd.DataFrame(data, columns=["Date", "Close"]))
