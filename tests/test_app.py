from pathlib import Path

from streamlit.testing.v1 import AppTest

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


def test_no_key_or_file_required_at_start(monkeypatch):
    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    run = AppTest.from_file(str(APP), default_timeout=60).run()
    run.selectbox[0].select("Upload CSV").run()
    assert not run.exception
    assert len(run.get("file_uploader")) == 1
    assert len(run.get("plotly_chart")) == 0
    run.selectbox[0].select("Alpha Vantage").run()
    assert not run.exception
    assert run.info or run.text_input
