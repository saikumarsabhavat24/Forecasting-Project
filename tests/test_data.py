from unittest.mock import Mock, patch

import pandas as pd
import pytest
import requests

from stockvision.data import DataError, SAMPLE, read_csv, fetch_daily, valid_symbol


def test_real_sample():
    series = read_csv(SAMPLE.read_bytes())
    assert len(series) == 245
    assert str(series.index.min().date()) == "2023-07-31"
    assert str(series.index.max().date()) == "2024-07-31"
    assert series.iloc[-1] == pytest.approx(1156.650024)


def test_clean_and_sort():
    raw = (
        pd.read_csv(SAMPLE)
        .iloc[::-1]
        .rename(columns={"Date": " date ", "Close": "CLOSE"})
    )
    result = read_csv(raw.to_csv(index=False).encode("utf-8-sig"))
    assert result.index.is_monotonic_increasing
    assert result.name == "Close"


@pytest.mark.parametrize(
    "raw, keyword",
    [
        (b"Date,Price\n2020-01-01,100", "Date and one Close"),
        (b"Date,Close\n2020-01-01,100", "90"),
        (b"Date,Close\n2020-01-01,NaN", "positive"),
        (b"Date,Close\n2020-01-01,-1", "positive"),
        (b"Date,Close\n2020-01-01,0", "positive"),
        (b"Date,Close\n2020-01-01,inf", "positive"),
        (b"Date,Close\n2020-01-01,12,2", "columns"),
        (b"Date,Close\n2020-01-01,100\n2020-01-01,101", "Duplicate"),
        (b"Date,Close\n2024-02-30,20", "YYYY-MM-DD"),
        (b"Date,Close\n2200-01-01,20", "future"),
        (b"Date,Close,close\n2024-02-01,10,10", "Date and one Close"),
        (b"Date,Close\n\xff,1", "UTF-8"),
        (b"a" * (5 * 1024**2 + 1), "5 MB"),
    ],
)
def test_bad_files(raw, keyword):
    with pytest.raises(DataError, match=keyword):
        read_csv(raw)


def test_symbol():
    assert valid_symbol(" reliance.bse ") == "RELIANCE.BSE"
    with pytest.raises(DataError):
        valid_symbol("ABC&key=xyz")


@patch("stockvision.data.requests.get")
def test_ticker_fetch(get):
    content = {
        str(d.date()): {"4. close": str(80 + i)}
        for i, d in enumerate(pd.bdate_range("2022-01-01", periods=100))
    }
    get.return_value = Mock()
    get.return_value.json.return_value = {"Time Series (Daily)": content}
    assert fetch_daily("ibm", "secret").iloc[-1] == 179
    assert get.call_args.kwargs["params"]["symbol"] == "IBM"
    assert get.call_args.kwargs["timeout"]
    assert get.call_args.kwargs["allow_redirects"] is False


@patch("stockvision.data.requests.get")
def test_provider_errors_keep_key_private(get):
    get.return_value.json.return_value = {"Information": "limit for key abcdef"}
    with pytest.raises(DataError, match="quota") as err:
        fetch_daily("IBM", "abcdef")
    assert "abcdef" not in str(err.value)
    get.side_effect = requests.Timeout("url?apikey=abcdef")
    with pytest.raises(DataError) as err:
        fetch_daily("IBM", "abcdef")
    assert "abcdef" not in str(err.value)
