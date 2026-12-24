from pathlib import Path

from streamlit.testing.v1 import AppTest

from stockvision.data import SAMPLE

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_default_dashboard_and_model_change():
    run = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not run.exception and not run.error and not run.warning
    assert [tab.label for tab in run.tabs] == [
        "Forecast",
        "Backtest",
        "Data & diagnostics",
    ]
    assert len(run.get("plotly_chart")) == 3
    assert "Download forecast" in [btn.label for btn in run.get("download_button")]
    run.selectbox[1].select("ARIMA")
    run.selectbox[2].select(7).run()
    assert not run.exception and not run.warning
    assert any("7 forecast steps" in x.label for x in run.expander)
    assert run.selectbox[1].value == "ARIMA"


def test_csv_upload_and_recovery():
    run = AppTest.from_file(str(APP), default_timeout=60).run()
    assert run.selectbox[0].options == ["Tata Motors", "Upload CSV"]
    run.selectbox[0].select("Upload CSV").run()
    assert not run.exception
    assert len(run.file_uploader) == 1
    assert not run.get("plotly_chart")
    assert "Download sample CSV" in [btn.label for btn in run.get("download_button")]

    run.file_uploader[0].upload(
        "bad.csv", b"Date,Price\n2020-01-01,50", "text/csv"
    ).run()
    assert "Date and one Close" in run.error[0].value
    assert not run.get("plotly_chart")

    run.file_uploader[0].clear().upload(
        "prices.csv", SAMPLE.read_bytes(), "text/csv"
    ).run()
    assert not run.error and not run.exception
    assert len(run.get("plotly_chart")) == 3
    assert "Download forecast" in [btn.label for btn in run.get("download_button")]
