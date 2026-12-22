"""StockVision Streamlit entry point. Run with python -m streamlit run app.py."""

from __future__ import annotations

from html import escape
import os
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from stockvision import charts
from stockvision.data import SAMPLE, DataError, fetch_daily, read_csv, valid_symbol
from stockvision.model import (
    BASELINE,
    HORIZONS,
    PERIODS,
    FitError,
    backtest,
    diagnostics,
    project,
)

st.set_page_config(
    page_title="StockVision · Forecast lab",
    page_icon=":material/monitoring:",
    layout="wide",
)
st.html(Path(__file__).parent / "stockvision" / "style.css")

# Keep calculations for uploaded data within the originating session.
cache = st.cache_data(scope="session", show_spinner=False, max_entries=6, ttl=1800)
compare = cache(backtest)
forecast_prices = cache(project)
analyse = cache(diagnostics)


# Only public ticker queries may be shared. The server credential is excluded.
@st.cache_data(show_spinner=False, ttl=3600, max_entries=32)
def market(symbol, _credential):
    return fetch_daily(symbol, _credential)


def provider_key():
    if os.environ.get("ALPHAVANTAGE_API_KEY"):
        return os.environ["ALPHAVANTAGE_API_KEY"]
    try:
        return st.secrets.get("ALPHAVANTAGE_API_KEY", "")
    except (StreamlitSecretNotFoundError, FileNotFoundError):
        return ""


def controls():
    with st.container(key="controls"):
        left, mid, right, last = st.columns([1.3, 1, 1, 1])
        source = left.selectbox(
            "Data source", ["Tata Motors", "Upload CSV", "Alpha Vantage"], key="source"
        )
        model = mid.selectbox("Forecast model", ["SARIMA", "ARIMA"])
        horizon = right.selectbox(
            "Forecast horizon", HORIZONS, index=2, format_func=lambda n: f"{n} sessions"
        )
        period = last.selectbox(
            "SARIMA cycle",
            PERIODS,
            index=1,
            format_func=lambda n: f"{n} observations",
            help="Used for the SARIMA comparison even when viewing ARIMA. "
            "Counts observed rows, not months.",
        )
        if source == "Tata Motors":
            history = read_csv(SAMPLE.read_bytes())
            title, ticker, currency = "Tata Motors", "TATAMOTORS.NS", "₹"
        elif source == "Upload CSV":
            upload = st.file_uploader(
                "Upload one stock with Date and Close columns",
                type=["csv"],
                max_upload_size=5,
                key="prices",
            )
            st.caption(
                "Use 90–2,500 unique daily rows with YYYY-MM-DD dates and positive closes. "
                "Prices are shown in the source currency."
            )
            if upload is None:
                st.download_button(
                    "Download sample CSV",
                    SAMPLE.read_bytes(),
                    file_name=SAMPLE.name,
                    mime="text/csv",
                    on_click="ignore",
                )
                st.stop()
            history = read_csv(upload.getvalue())
            title, ticker, currency = "Uploaded prices", "CSV", ""
        else:
            key = provider_key()
            if not key:
                st.info(
                    "Online prices are optional. Set ALPHAVANTAGE_API_KEY in Streamlit secrets "
                    "to enable ticker lookup, or choose Tata Motors or Upload CSV."
                )
                st.stop()
            with st.form("ticker"):
                symbol = st.text_input(
                    "Alpha Vantage ticker", value="IBM", max_chars=24
                )
                submit = st.form_submit_button("Load daily prices", type="primary")
            if submit:
                st.session_state.pop("ticker_loaded", None)
                st.session_state.ticker_loaded = valid_symbol(symbol)
            if "ticker_loaded" not in st.session_state:
                st.stop()
            title, ticker, currency = st.session_state.ticker_loaded, "DAILY", ""
            with st.spinner("Loading daily closes…"):
                history = market(title, key)
            st.caption(
                "Daily closes in the listing currency. Ticker results are cached for one hour."
            )
    return history, title, ticker, currency, model, horizon, period


def price(value, currency):
    if value == 0 or 0.01 <= abs(value) < 1e7:
        return f"{currency}{value:,.2f}"
    return f"{currency}{value:.4g}"


def download(label, frame, filename, *, index=False):
    st.download_button(
        label,
        frame.to_csv(index=index, date_format="%Y-%m-%d"),
        file_name=f"stockvision-{filename}.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",
    )


def chart(figure):
    st.plotly_chart(
        figure,
        theme=None,
        width="stretch",
        config={"displayModeBar": False, "scrollZoom": False, "responsive": True},
    )


def summary(history, currency, model, horizon, forward, scores):
    latest = history.iloc[-1]
    point = interval = change = "Unavailable"
    if forward is not None:
        end = forward.iloc[-1]
        point = price(end["Forecast"], currency)
        change = f"{(end['Forecast'] / latest - 1):+.2%} vs last close"
        interval = (
            f"{price(end['Lower 95%'], currency)} – {price(end['Upper 95%'], currency)}"
        )
    error = (
        f"{scores.loc[model, 'MAPE (%)']:.2f}%"
        if model in scores.index
        else "Unavailable"
    )
    items = [
        ("Last close", price(latest, currency), history.index[-1].strftime("%d %b %Y")),
        (f"Session {horizon} forecast", point, change),
        ("95% prediction interval", interval, f"At session {horizon}"),
        ("Backtest MAPE", error, f"{model} · last {horizon} closes"),
    ]
    cards = "".join(
        f'<div class="stat"><div class="stat-label">{name}</div>'
        f'<div class="amount">{value}</div><div class="stat-foot">{note}</div></div>'
        for name, value, note in items
    )
    st.html(f'<div class="metrics">{cards}</div>')


def show_forecast(history, forward, model, horizon, cycle):
    if forward is None:
        st.info("Choose a different model or review the backtest and history.")
        return
    if (forward["Lower 95%"] < 0).any():
        st.warning(
            "This statistical model can produce negative bounds. Interpret the interval cautiously."
        )
    with st.container(key="chart", gap="small"):
        left, right = st.columns([2, 1], vertical_alignment="center")
        with right:
            window = st.segmented_control(
                "History shown",
                [60, 120, "All"],
                default=120,
                required=True,
                label_visibility="collapsed",
                width="stretch",
                format_func=lambda n: n if n == "All" else f"{n} rows",
            )
        with left:
            st.html(
                '<div class="section">Closing price and forecast</div>'
                '<div class="legend"><span><i></i>Observed</span>'
                f'<span><i class="forecast"></i>{model}</span>'
                '<span><i class="interval"></i>95% interval</span></div>'
            )
        recent = history if window == "All" else history.tail(window)
        chart(charts.outlook(recent, forward, model, True))
        st.caption(
            "The dotted line marks the last observation. Dates beyond it are estimated weekdays "
            "and may include exchange holidays. The shaded band reflects model uncertainty."
        )
        order = f"(4, 1, 2)(1, 0, 0, {cycle})" if cycle else "(4, 1, 2)"
        with st.expander(f"View all {horizon} forecast steps"):
            st.dataframe(
                forward.style.format(
                    {
                        "Estimated date": "{:%d %b %Y}",
                        "Forecast": "{:,.3f}",
                        "Lower 95%": "{:,.3f}",
                        "Upper 95%": "{:,.3f}",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
        export = forward.assign(Model=model, Order=order, Cutoff=history.index[-1])
        download("Download forecast", export, f"{model.lower()}-{horizon}")


def show_backtest(history, comparison, horizon, period):
    with st.container(key="test"):
        train = history.iloc[:-horizon]
        pred, scores = comparison.predictions, comparison.scores
        st.subheader("How well did the models predict known prices?")
        st.caption(
            f"Trained on {len(train):,} closes through {train.index[-1]:%d %b %Y}. "
            f"Tested on {horizon} unseen closes from {pred.index[0]:%d %b %Y} "
            f"to {pred.index[-1]:%d %b %Y}. No updates during the test."
        )
        for issue in comparison.problems:
            st.warning(issue)
        if len(scores) > 1:
            winner = scores.index[0]
            if winner == BASELINE:
                st.markdown(
                    "**The last-close baseline had the lowest or joint-lowest MAE on this split.**"
                )
            else:
                st.markdown(
                    f"**{winner} had the lowest MAE on this split.** "
                    "One test window cannot establish a consistent advantage."
                )
        st.dataframe(scores.style.format("{:,.3f}"), width="stretch")
        st.caption(
            "Lower values indicate smaller errors. MAE is the average absolute miss in price "
            "units. RMSE gives larger misses more weight. MAPE expresses the average absolute "
            "miss as a percentage of the actual price."
        )
        chart(charts.holdout(pred))
        st.caption(
            "Last close repeats the final training price at every step. ARIMA uses (4, 1, 2). "
            f"SARIMA adds (1, 0, 0, {period}). The Forecast tab refits the selected model "
            "using the full history, including this test window."
        )
        with st.container(horizontal=True):
            download("Backtest prices", pred, "backtest", index=True)
            download("Error metrics", scores, "metrics", index=True)


def show_data(history, horizon):
    with st.container(key="data"):
        st.subheader("Training diagnostics")
        st.caption(
            f"These checks use only the first {len(history) - horizon:,} closes. "
            "The final test window stays separate."
        )
        try:
            tests, lags = analyse(history.iloc[:-horizon])
            st.markdown(
                f"Augmented Dickey–Fuller p-values for **price** ({tests['Closing price']:.3g}) "
                f"and **daily change** ({tests['First difference']:.3g})."
            )
            st.caption(
                "At the 5% threshold, a p-value below 0.05 is evidence against a unit root. "
                "It does not establish predictability."
            )
            chart(charts.correlations(lags))
            st.caption(
                "ACF measures correlation between daily changes and earlier changes. "
                "PACF controls for the intervening lags. These plots do not select the model automatically."
            )
        except FitError as exc:
            st.info(str(exc))
        st.subheader("Price history")
        st.dataframe(
            history.to_frame()
            .sort_index(ascending=False)
            .style.format({"Close": "{:,.4f}"}),
            width="stretch",
            height=260,
        )
        download("Download history", history.to_frame(), "history", index=True)


def main():
    status = {
        "Tata Motors": "Historical sample",
        "Upload CSV": "Uploaded CSV",
        "Alpha Vantage": "Alpha Vantage",
    }[st.session_state.get("source", "Tata Motors")]
    st.html(f"""<div class="mast"><div class="brand">
        <span class="mark" aria-hidden="true"><i></i><i></i><i></i></span>
        <span>Stock<b>Vision</b></span><span class="sub">Time series lab</span></div>
        <div class="status">{status}</div></div>""")
    try:
        history, title, ticker, currency, model, horizon, period = controls()
    except (DataError, OSError) as exc:
        st.error(
            str(exc)
            if isinstance(exc, DataError)
            else "Sample file unavailable. Please upload a CSV."
        )
        return
    st.html(f"""<div class="titlebar"><div class="hero-heading">
        <div class="title" role="heading" aria-level="1">{escape(title)}</div>
        <span class="code">{ticker}</span></div>
        <span class="date">{history.index[0]:%d %b %Y} – {history.index[-1]:%d %b %Y}
        &nbsp; · &nbsp; {len(history):,} closes</span></div>""")
    cycle = period if model == "SARIMA" else 0
    with st.spinner("Fitting models and checking past predictions…"):
        comparison = compare(history, horizon, period)
        try:
            forward = forecast_prices(history, horizon, cycle)
        except FitError as exc:
            forward = None
            st.warning(f"{model} forecast unavailable. {exc}")
    summary(history, currency, model, horizon, forward, comparison.scores)
    future, past, data = st.tabs(["Forecast", "Backtest", "Data & diagnostics"])
    with future:
        show_forecast(history, forward, model, horizon, cycle)
    with past:
        show_backtest(history, comparison, horizon, period)
    with data:
        show_data(history, horizon)
    st.html(
        '<div class="disclaimer">Educational forecasts only. This is not investment advice.</div>'
    )


if __name__ == "__main__":
    main()
