"""Plotly figures. The chart dates beyond the cutoff are estimated weekdays."""

import pandas as pd
import plotly.graph_objects as go

from stockvision.model import BASELINE

INK, TEAL, BLUE, VIOLET, MUTED = "#172F45", "#008679", "#3167CB", "#7555C6", "#64798A"
CURVES = {
    "Actual": (TEAL, "solid"),
    BASELINE: ("#9A6B27", "dot"),
    "ARIMA": (BLUE, "dash"),
    "SARIMA": (VIOLET, "dashdot"),
}


def style(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=8, t=16, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=MUTED, size=12),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", font_color=INK),
        showlegend=False,
        dragmode=False,
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        nticks=6,
        fixedrange=True,
        tickformat="%d %b\n%Y",
        hoverformat="%d %b %Y",
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="#E8EEF2",
        zeroline=False,
        nticks=6,
        fixedrange=True,
        tickformat=",.2f",
        side="right",
        automargin=True,
    )
    return fig


def series_line(fig, dates, values, name, color, dash="solid", width=2.4):
    fig.add_scatter(
        x=list(dates),
        y=list(values),
        name=name,
        mode="lines",
        line=dict(color=color, dash=dash, width=width),
        hovertemplate=name + " · %{y:,.2f}<extra></extra>",
    )


def outlook(history: pd.Series, forecast: pd.DataFrame, model: str, band: bool):
    fig = go.Figure()
    cutoff, last = history.index[-1], history.iloc[-1]
    dates = [cutoff, *forecast["Estimated date"]]
    if band:
        for field, fill in (("Upper 95%", None), ("Lower 95%", "tonexty")):
            fig.add_scatter(
                x=dates,
                y=[last, *forecast[field]],
                mode="lines",
                line=dict(width=0),
                fill=fill,
                name=field,
                fillcolor="rgba(117,85,198,0.14)",
                hoverinfo="skip",
            )
    series_line(fig, history.index, history, "Close", TEAL)
    series_line(fig, dates, [last, *forecast["Forecast"]], model, VIOLET, "dash")
    fig.add_vline(x=cutoff, line_color="#90A2AF", line_width=1, line_dash="dot")
    fig.add_scatter(
        x=[cutoff, dates[-1]],
        y=[last, forecast["Forecast"].iloc[-1]],
        mode="markers",
        marker=dict(size=10, color=[TEAL, VIOLET], line=dict(width=2, color="white")),
        hoverinfo="skip",
    )
    return style(fig)


def holdout(predictions: pd.DataFrame):
    fig = go.Figure()
    for name in predictions:
        color, dash = CURVES[name]
        series_line(
            fig,
            predictions.index,
            predictions[name],
            name,
            color,
            dash,
            width=2.8 if name == "Actual" else 2,
        )
    style(fig, 320)
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font_size=12),
    )
    fig.update_xaxes(
        tickformat="%d %b", dtick=86400000 if len(predictions) == 7 else None
    )
    return fig


def correlations(lags: pd.DataFrame):
    fig = go.Figure()
    for col, color in zip(lags, [TEAL, VIOLET]):
        fig.add_bar(
            x=lags.index.tolist(),
            y=lags[col].tolist(),
            name=col,
            marker_color=color,
            hovertemplate="%{y:.3f}<extra></extra>",
        )
    style(fig, 270)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.18))
    fig.update_xaxes(
        tickformat="d", hoverformat="d", dtick=1, title="Lag (observations)"
    )
    fig.update_yaxes(zeroline=True, zerolinecolor=MUTED)
    return fig
