"""Monitoring dashboard for M5 training runs.

Enhanced with:
- WRMSSE as primary metric (with per-level breakdown)
- Separated metric scales (no mixing RMSE + SMAPE on one axis)
- Baseline comparison panel
- Training run history table
- Manual refresh button
- All new fields from updated metrics.py / training.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from m5_forecasting.config import get_metrics_path, load_settings
from m5_forecasting.logging_utils import configure_logging
from m5_forecasting.utils import read_jsonl

logger = logging.getLogger(__name__)

# ── colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    "bg":          "#0d0f14",
    "surface":     "#13161d",
    "surface2":    "#1a1e28",
    "border":      "#252936",
    "text":        "#e8eaf0",
    "muted":       "#6b7280",
    "wrmsse":      "#6ee7b7",   # teal-green  → primary
    "rmse":        "#93c5fd",   # sky-blue
    "rmse_log":    "#c4b5fd",   # violet
    "smape":       "#fcd34d",   # amber
    "mae":         "#f9a8d4",   # pink
    "baseline":    "#fb923c",   # orange
    "good":        "#34d399",
    "warn":        "#fbbf24",
    "bad":         "#f87171",
}

LEVEL_COLORS = [
    "#6ee7b7","#34d399","#059669",
    "#93c5fd","#60a5fa","#3b82f6",
    "#c4b5fd","#a78bfa","#8b5cf6",
    "#fcd34d","#fbbf24","#f59e0b",
]

PLOT_LAYOUT = dict(
    paper_bgcolor=PALETTE["surface"],
    plot_bgcolor=PALETTE["surface"],
    font=dict(family="'DM Mono', 'Fira Code', monospace", color=PALETTE["text"], size=12),
    margin=dict(l=48, r=24, t=48, b=48),
    xaxis=dict(gridcolor=PALETTE["border"], linecolor=PALETTE["border"], zerolinecolor=PALETTE["border"]),
    yaxis=dict(gridcolor=PALETTE["border"], linecolor=PALETTE["border"], zerolinecolor=PALETTE["border"]),
)

LEVEL_LABELS = [
    "All","State","Store","Category","Department",
    "State×Cat","State×Dept","Store×Cat","Store×Dept",
    "Item","Item×State","Item×Store",
]


def load_metric_frame(config_path: str | Path | None = None) -> pd.DataFrame:
    settings = load_settings(config_path)
    rows = read_jsonl(get_metrics_path(settings))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _empty_fig(title: str):
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=PALETTE["muted"])),
        annotations=[dict(
            text="No training runs logged yet",
            showarrow=False,
            font=dict(size=13, color=PALETTE["muted"]),
        )],
        **PLOT_LAYOUT,
    )
    return fig


def _threshold_color(value: float, threshold: float) -> str:
    if pd.isna(value):
        return PALETTE["muted"]
    ratio = value / threshold if threshold else 1.0
    if ratio < 0.75:
        return PALETTE["good"]
    if ratio < 1.0:
        return PALETTE["warn"]
    return PALETTE["bad"]


def build_app(config_path: str | Path | None = None):
    import dash
    from dash import Input, Output, State, dcc, html, dash_table
    import plotly.graph_objects as go
    import plotly.express as px

    settings = load_settings(config_path)
    wrmsse_threshold = getattr(settings.monitoring, "alert_wrmsse_threshold", 0.75)
    smape_threshold  = settings.monitoring.alert_smape_threshold

    app = dash.Dash(
        __name__,
        title="M5 Forecast Monitor",
        external_stylesheets=[
            "https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;600;700&display=swap"
        ],
    )

    # ── helpers ───────────────────────────────────────────────────────────────
    def card(label: str, value: str, color: str, sub: str = ""):
        return html.Div(style={
            "background": PALETTE["surface"],
            "border": f"1px solid {PALETTE['border']}",
            "borderLeft": f"3px solid {color}",
            "borderRadius": "8px",
            "padding": "18px 20px",
            "flex": "1",
            "minWidth": "140px",
        }, children=[
            html.P(label, style={"margin": 0, "fontSize": "11px", "color": PALETTE["muted"],
                                 "letterSpacing": "0.08em", "textTransform": "uppercase",
                                 "fontFamily": "'DM Mono', monospace"}),
            html.Div(value, style={"margin": "8px 0 2px", "fontSize": "26px", "fontWeight": "600",
                                   "color": color, "fontFamily": "'DM Mono', monospace",
                                   "lineHeight": "1"}),
            html.P(sub, style={"margin": 0, "fontSize": "11px", "color": PALETTE["muted"]}),
        ])

    def section_header(text: str):
        return html.Div(text, style={
            "fontFamily": "'DM Mono', monospace",
            "fontSize": "11px",
            "letterSpacing": "0.12em",
            "textTransform": "uppercase",
            "color": PALETTE["muted"],
            "borderBottom": f"1px solid {PALETTE['border']}",
            "paddingBottom": "8px",
            "marginBottom": "16px",
            "marginTop": "32px",
        })

    # ── layout ────────────────────────────────────────────────────────────────
    app.layout = html.Div(style={
        "minHeight": "100vh",
        "background": PALETTE["bg"],
        "padding": "32px 36px",
        "fontFamily": "'DM Sans', sans-serif",
        "color": PALETTE["text"],
        "boxSizing": "border-box",
    }, children=[

        # header
        html.Div(style={"display": "flex", "justifyContent": "space-between", "alignItems": "flex-start",
                        "marginBottom": "28px"}, children=[
            html.Div([
                html.Div("M5 FORECAST MONITOR", style={
                    "fontFamily": "'DM Mono', monospace", "fontSize": "11px",
                    "letterSpacing": "0.18em", "color": PALETTE["muted"], "marginBottom": "6px",
                }),
                html.H1(f"{settings.project.name}", style={
                    "margin": 0, "fontSize": "28px", "fontWeight": "700",
                    "color": PALETTE["text"], "letterSpacing": "-0.02em",
                }),
                html.Div(f"v{settings.project.version}", style={
                    "fontFamily": "'DM Mono', monospace", "fontSize": "12px",
                    "color": PALETTE["muted"], "marginTop": "4px",
                }),
            ]),
            html.Button("↻  Refresh", id="refresh-btn", n_clicks=0, style={
                "background": PALETTE["surface2"],
                "border": f"1px solid {PALETTE['border']}",
                "borderRadius": "6px",
                "color": PALETTE["text"],
                "fontFamily": "'DM Mono', monospace",
                "fontSize": "12px",
                "padding": "8px 18px",
                "cursor": "pointer",
                "letterSpacing": "0.05em",
            }),
        ]),

        # KPI cards row
        section_header("Latest Run — Key Metrics"),
        html.Div(id="kpi-cards", style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
                                        "marginBottom": "8px"}),

        # WRMSSE level breakdown
        section_header("WRMSSE — Per Aggregation Level"),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px"}, children=[
            dcc.Graph(id="wrmsse-levels-bar",  config={"displayModeBar": False}),
            dcc.Graph(id="wrmsse-trend",        config={"displayModeBar": False}),
        ]),

        # Secondary metrics — intentionally split by scale
        section_header("Secondary Metrics — Scale-Separated"),
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px"}, children=[
            dcc.Graph(id="abs-metrics-trend",  config={"displayModeBar": False}),
            dcc.Graph(id="pct-metrics-trend",  config={"displayModeBar": False}),
        ]),

        # Baseline comparison
        section_header("Baseline Comparison"),
        dcc.Graph(id="baseline-comparison", config={"displayModeBar": False}),

        # Run history table
        section_header("Training Run History"),
        html.Div(id="history-table", style={"marginBottom": "48px"}),

        # auto-refresh every 60 s + manual trigger
        dcc.Interval(id="auto-refresh", interval=60_000, n_intervals=0),
    ])

    # ── callback ──────────────────────────────────────────────────────────────
    @app.callback(
        Output("kpi-cards",           "children"),
        Output("wrmsse-levels-bar",   "figure"),
        Output("wrmsse-trend",        "figure"),
        Output("abs-metrics-trend",   "figure"),
        Output("pct-metrics-trend",   "figure"),
        Output("baseline-comparison", "figure"),
        Output("history-table",       "children"),
        Input("auto-refresh",  "n_intervals"),
        Input("refresh-btn",   "n_clicks"),
    )
    def refresh(_auto, _manual):
        import plotly.graph_objects as go

        frame = load_metric_frame(config_path)

        # ── empty state ───────────────────────────────────────────────────
        if frame.empty:
            empty_cards = [
                card("Runs", "0", PALETTE["muted"]),
                card("WRMSSE", "n/a", PALETTE["muted"]),
                card("SMAPE", "n/a", PALETTE["muted"]),
                card("RMSE", "n/a", PALETTE["muted"]),
            ]
            empty_figs = [_empty_fig(t) for t in [
                "WRMSSE by Level", "WRMSSE Trend",
                "RMSE / MAE Trend", "SMAPE Trend",
                "Baseline Comparison",
            ]]
            return empty_cards, *empty_figs, html.P("No runs yet.", style={"color": PALETTE["muted"]})

        latest = frame.iloc[-1]

        # ── KPI cards ─────────────────────────────────────────────────────
        wrmsse_val = latest.get("backtest_wrmsse", float("nan"))
        smape_val  = latest.get("backtest_smape",  float("nan"))
        rmse_val   = latest.get("backtest_rmse",   float("nan"))
        mae_val    = latest.get("backtest_mae",    float("nan"))
        mode       = str(latest.get("forecast_mode", "unknown"))
        n_runs     = len(frame)

        wrmsse_color = _threshold_color(wrmsse_val, wrmsse_threshold)
        smape_color  = _threshold_color(smape_val,  smape_threshold)

        kpi_cards = [
            card("Training Runs",  str(n_runs),
                 PALETTE["text"]),
            card("WRMSSE",
                 f"{wrmsse_val:.4f}" if not pd.isna(wrmsse_val) else "n/a",
                 wrmsse_color,
                 f"threshold {wrmsse_threshold:.2f}"),
            card("SMAPE",
                 f"{smape_val:.2f}%" if not pd.isna(smape_val) else "n/a",
                 smape_color,
                 f"threshold {smape_threshold:.1f}%"),
            card("RMSE",
                 f"{rmse_val:.4f}" if not pd.isna(rmse_val) else "n/a",
                 PALETTE["rmse"]),
            card("RMSE log",
                 f"{latest.get('backtest_rmse_log', float('nan')):.4f}",
                 PALETTE["rmse_log"]),
            card("MAE",
                 f"{mae_val:.4f}" if not pd.isna(mae_val) else "n/a",
                 PALETTE["mae"]),
            card("Forecast Mode", mode, PALETTE["muted"]),
        ]

        # ── WRMSSE per-level bar (latest run) ─────────────────────────────
        levels_dict = latest.get("backtest_wrmsse_levels", {})
        if levels_dict and isinstance(levels_dict, dict):
            level_values = list(levels_dict.values())[:12]
            level_names  = LEVEL_LABELS[:len(level_values)]
        else:
            level_values, level_names = [], []

        if level_values:
            lvl_bar = go.Figure(go.Bar(
                x=level_names,
                y=level_values,
                marker_color=LEVEL_COLORS[:len(level_values)],
                text=[f"{v:.3f}" for v in level_values],
                textposition="outside",
                textfont=dict(size=10, family="'DM Mono', monospace"),
            ))
            lvl_bar.add_hline(
                y=float(wrmsse_val) if not pd.isna(wrmsse_val) else 0,
                line_dash="dot", line_color=PALETTE["wrmsse"],
                annotation_text="mean", annotation_font_color=PALETTE["wrmsse"],
            )
        else:
            lvl_bar = _empty_fig("WRMSSE by Aggregation Level")

        lvl_bar.update_layout(
            title="WRMSSE by Aggregation Level (latest run)",
            yaxis_title="WRMSSE",
            **PLOT_LAYOUT,
        )
        lvl_bar.update_xaxes(tickangle=-30)

        # ── WRMSSE trend ──────────────────────────────────────────────────
        wrmsse_trend = go.Figure()
        if "backtest_wrmsse" in frame.columns:
            wrmsse_trend.add_trace(go.Scatter(
                x=frame["timestamp"], y=frame["backtest_wrmsse"],
                mode="lines+markers",
                name="WRMSSE",
                line=dict(color=PALETTE["wrmsse"], width=2),
                marker=dict(size=6),
            ))
            wrmsse_trend.add_hline(
                y=wrmsse_threshold, line_dash="dash",
                line_color=PALETTE["warn"],
                annotation_text=f"alert {wrmsse_threshold}",
                annotation_font_color=PALETTE["warn"],
            )
        wrmsse_trend.update_layout(
            title="WRMSSE Over Training Runs",
            yaxis_title="WRMSSE",
            **PLOT_LAYOUT,
        )

        # ── absolute metrics trend (RMSE, RMSE_log, MAE) ─────────────────
        # These share the same unit (units of sales), so they can share an axis.
        abs_trend = go.Figure()
        for col, name, color in [
            ("backtest_rmse",     "RMSE",     PALETTE["rmse"]),
            ("backtest_rmse_log", "RMSE log", PALETTE["rmse_log"]),
            ("backtest_mae",      "MAE",      PALETTE["mae"]),
        ]:
            if col in frame.columns:
                abs_trend.add_trace(go.Scatter(
                    x=frame["timestamp"], y=frame[col],
                    mode="lines+markers", name=name,
                    line=dict(color=color, width=2),
                    marker=dict(size=5),
                ))
        abs_trend.update_layout(
            title="RMSE / RMSE-log / MAE Trend",
            yaxis_title="Value (sales units)",
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
            **PLOT_LAYOUT,
        )

        # ── percentage metric trend (SMAPE only — different scale) ────────
        pct_trend = go.Figure()
        if "backtest_smape" in frame.columns:
            pct_trend.add_trace(go.Scatter(
                x=frame["timestamp"], y=frame["backtest_smape"],
                mode="lines+markers", name="SMAPE (%)",
                line=dict(color=PALETTE["smape"], width=2),
                marker=dict(size=5),
                fill="tozeroy",
                fillcolor="rgba(252,211,77,0.07)",
            ))
            pct_trend.add_hline(
                y=smape_threshold, line_dash="dash",
                line_color=PALETTE["warn"],
                annotation_text=f"alert {smape_threshold}%",
                annotation_font_color=PALETTE["warn"],
            )
        pct_trend.update_layout(
            title="SMAPE (%) Trend",
            yaxis_title="SMAPE %",
            **PLOT_LAYOUT,
        )

        # ── baseline comparison ───────────────────────────────────────────
        baseline_dict = latest.get("baseline_metrics", {})
        baseline_fig = go.Figure()

        if baseline_dict and isinstance(baseline_dict, dict):
            # baseline_metrics is {model_name: {metric: value}}
            # We compare RMSE across baselines + our model
            names, rmse_vals, smape_vals = [], [], []
            for model_name, m in baseline_dict.items():
                if isinstance(m, dict):
                    names.append(model_name)
                    rmse_vals.append(m.get("RMSE", float("nan")))
                    smape_vals.append(m.get("SMAPE (%)", m.get("SMAPE", float("nan"))))

            # Add our model
            names.append("LightGBM")
            rmse_vals.append(rmse_val)
            smape_vals.append(smape_val)

            colors = [PALETTE["baseline"]] * len(baseline_dict) + [PALETTE["wrmsse"]]

            baseline_fig.add_trace(go.Bar(
                name="RMSE",
                x=names, y=rmse_vals,
                marker_color=colors,
                text=[f"{v:.3f}" if not pd.isna(v) else "n/a" for v in rmse_vals],
                textposition="outside",
                textfont=dict(size=10),
                yaxis="y",
            ))
            baseline_fig.add_trace(go.Scatter(
                name="SMAPE (%)",
                x=names, y=smape_vals,
                mode="lines+markers",
                line=dict(color=PALETTE["smape"], width=2, dash="dot"),
                marker=dict(size=8),
                yaxis="y2",
            ))
            baseline_fig.update_layout(
                yaxis=dict(title="RMSE", gridcolor=PALETTE["border"],
                           linecolor=PALETTE["border"], zerolinecolor=PALETTE["border"]),
                yaxis2=dict(title="SMAPE (%)", overlaying="y", side="right",
                            gridcolor="rgba(0,0,0,0)", showgrid=False),
                barmode="group",
                legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
            )
        else:
            baseline_fig = _empty_fig("Baseline Comparison")

        baseline_fig.update_layout(
            title="Model vs Baselines (latest run)",
            **PLOT_LAYOUT,
        )

        # ── history table ─────────────────────────────────────────────────
        display_cols = {
            "timestamp":        "Timestamp",
            "forecast_mode":    "Mode",
            "backtest_wrmsse":  "WRMSSE",
            "backtest_rmse":    "RMSE",
            "backtest_rmse_log":"RMSE log",
            "backtest_smape":   "SMAPE %",
            "backtest_mae":     "MAE",
        }
        hist = frame[[c for c in display_cols if c in frame.columns]].copy()
        hist = hist.rename(columns=display_cols)
        hist = hist.sort_values("Timestamp", ascending=False).reset_index(drop=True)

        # format floats
        for col in ["WRMSSE","RMSE","RMSE log","SMAPE %","MAE"]:
            if col in hist.columns:
                hist[col] = hist[col].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "n/a")
        if "Timestamp" in hist.columns:
            hist["Timestamp"] = hist["Timestamp"].astype(str).str[:19]

        table = dash_table.DataTable(
            data=hist.to_dict("records"),
            columns=[{"name": c, "id": c} for c in hist.columns],
            style_table={"overflowX": "auto"},
            style_header={
                "backgroundColor": PALETTE["surface2"],
                "color": PALETTE["muted"],
                "fontFamily": "'DM Mono', monospace",
                "fontSize": "11px",
                "letterSpacing": "0.06em",
                "textTransform": "uppercase",
                "border": f"1px solid {PALETTE['border']}",
                "borderBottom": f"2px solid {PALETTE['border']}",
                "padding": "10px 14px",
            },
            style_cell={
                "backgroundColor": PALETTE["surface"],
                "color": PALETTE["text"],
                "fontFamily": "'DM Mono', monospace",
                "fontSize": "12px",
                "border": f"1px solid {PALETTE['border']}",
                "padding": "9px 14px",
                "textAlign": "left",
            },
            style_data_conditional=[
                {
                    "if": {"row_index": 0},
                    "borderLeft": f"3px solid {PALETTE['wrmsse']}",
                    "color": PALETTE["wrmsse"],
                },
            ],
            page_size=10,
            sort_action="native",
        )

        return kpi_cards, lvl_bar, wrmsse_trend, abs_trend, pct_trend, baseline_fig, table

    return app


def main() -> None:
    configure_logging()
    settings = load_settings()
    logger.info(
        "Dashboard listening on http://%s:%d",
        settings.api.host,
        settings.monitoring.dashboard_port,
    )
    app = build_app()
    app.run(
        host=settings.api.host,
        port=settings.monitoring.dashboard_port,
        debug=False,
    )