import pandas as pd
import pytest

from stockvision.data import DataError, SAMPLE, read_csv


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


def test_two_column_sample_round_trip():
    sample = read_csv(SAMPLE.read_bytes())
    exported = sample.to_frame().to_csv(date_format="%Y-%m-%d").encode()
    assert exported.splitlines()[0] == b"Date,Close"
    pd.testing.assert_series_equal(read_csv(exported), sample)


def test_too_many_rows():
    with pytest.raises(DataError, match="2,500"):
        read_csv(b"Date,Close\n" + 2501 * b"2020-01-01,5\n")


def test_no_observations():
    with pytest.raises(DataError, match="No price rows"):
        read_csv(b"Date,Close\n")
