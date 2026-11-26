"""Local Streamlit dashboard for the paint-shop quality pipeline."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from reference import pandas_pipeline

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path(
    os.environ.get("PAINTQA_DATA_DIR", str(ROOT / "data" / "sample"))
).expanduser()

st.set_page_config(
    page_title="Paint-shop Quality Dashboard",
    page_icon="🎨",
    layout="wide",
)

st.html(
    """
    <style>
    @keyframes dashboard-gradient {
        0%, 100% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
    }

    .stApp {
        background: linear-gradient(
            125deg,
            #f5f8fc 0%,
            #eaf3f8 32%,
            #f5f7fb 68%,
            #e9f5f1 100%
        );
        background-size: 220% 220%;
        animation: dashboard-gradient 28s ease-in-out infinite;
    }

    [data-testid="stHeader"] {
        background: rgba(245, 248, 252, 0.72);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #edf4f8 0%, #f5f7fb 58%, #eaf4f1 100%);
        border-right: 1px solid rgba(32, 75, 96, 0.10);
    }

    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: #17364a;
        letter-spacing: -0.025em;
    }

    [data-testid="stMetric"] {
        padding: 1rem 1.15rem;
        border: 1px solid rgba(45, 93, 112, 0.12);
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.76);
        box-shadow: 0 8px 24px rgba(24, 53, 74, 0.055);
        transition: transform 180ms ease, box-shadow 180ms ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 13px 28px rgba(24, 53, 74, 0.11);
    }

    [data-testid="stMetricLabel"] {
        color: #527084;
    }

    [data-testid="stMetricValue"] {
        color: #17364a;
    }

    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.4rem;
        border-bottom: 1px solid rgba(32, 75, 96, 0.13);
    }

    [data-testid="stTabs"] button[role="tab"] {
        border-radius: 10px 10px 0 0;
        transition: background-color 160ms ease, color 160ms ease;
    }

    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #087e78;
        background: rgba(8, 126, 120, 0.09);
    }

    [data-testid="stPlotlyChart"] {
        padding: 0.45rem;
        border: 1px solid rgba(45, 93, 112, 0.10);
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.78);
        box-shadow: 0 8px 24px rgba(24, 53, 74, 0.045);
        transition: transform 180ms ease, box-shadow 180ms ease;
    }

    [data-testid="stPlotlyChart"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 28px rgba(24, 53, 74, 0.09);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid rgba(45, 93, 112, 0.10);
        border-radius: 14px;
        overflow: hidden;
        background: rgba(255, 255, 255, 0.80);
    }

    @media (prefers-reduced-motion: reduce) {
        .stApp {
            animation: none;
            background-position: 50% 50%;
        }

        [data-testid="stMetric"],
        [data-testid="stPlotlyChart"],
        [data-testid="stTabs"] button[role="tab"] {
            transition: none;
        }
    }
    </style>
    """
)


@st.cache_data(show_spinner="Running the quality pipeline...")
def load_pipeline(data_dir: str) -> dict:
    return pandas_pipeline.run(data_dir=data_dir, write=False)


st.title("Paint-shop Quality Dashboard")
st.caption("Bronze → silver → gold | Quality gates, process signals, and retrieval-ready records")

with st.sidebar:
    st.header("Data")
    data_dir = st.text_input("Dataset folder", value=str(DEFAULT_DATA_DIR))
    st.caption("Folder must contain raw_inspections.csv and station_master.csv.")

data_path = Path(data_dir).expanduser()
required_files = ("raw_inspections.csv", "station_master.csv")
missing_files = [name for name in required_files if not (data_path / name).is_file()]
if missing_files:
    st.error(f"Dataset folder is missing: {', '.join(missing_files)}")
    st.stop()

result = load_pipeline(str(data_path.resolve()))
summary = result["summary"]
clean = result["clean"]

with st.sidebar:
    st.header("Filters")
    filters = (
        ("line", "Line"),
        ("station_id_clean", "Station"),
        ("shift_clean", "Shift"),
        ("defect_type_clean", "Defect type"),
    )
    selected = {}
    for column, label in filters:
        options = ["All"] + sorted(clean[column].dropna().astype(str).unique().tolist())
        selected[column] = st.selectbox(label, options)
    if st.button("Clear chart selections"):
        for key in ("chart_defects", "chart_stations", "chart_weeks", "chart_rejects"):
            st.session_state.pop(key, None)

filtered = clean.copy()
for column, value in selected.items():
    if value != "All":
        filtered = filtered[filtered[column].astype(str) == value]

total_rows = summary["bronze_rows"]
reject_rows = summary["silver_reject_rows"]
accepted_rate = summary["silver_clean_rows"] / total_rows if total_rows else 0
rework_rate = filtered["rework_flag_clean"].mean() if not filtered.empty else 0

overview, quality, signals, retrieval = st.tabs(
    ["Operations", "Quality gates", "Process signals", "LLM data"]
)

metrics = st.columns(5)
metrics[0].metric("Source records", f"{total_rows:,}")
metrics[1].metric("Clean records", f"{summary['silver_clean_rows']:,}")
metrics[2].metric("Quarantined", f"{reject_rows:,}")
metrics[3].metric("Acceptance rate", f"{accepted_rate:.1%}")
metrics[4].metric("Filtered rework rate", f"{rework_rate:.1%}")

with overview:
    st.subheader("Filtered production overview")
    st.caption(f"{len(filtered):,} clean records match the selected filters.")
    if filtered.empty:
        st.info("No clean records match these filters.")
    else:
        st.caption(
            "Hover to inspect values; click or drag across chart marks to drill down. "
            "Use the sidebar button to clear chart selections."
        )
        left, right = st.columns(2)
        defect_counts = (
            filtered.groupby("defect_type_clean")
            .size()
            .sort_values(ascending=False)
            .rename_axis("Defect type")
            .rename("Defects")
            .to_frame()
            .reset_index()
        )
        left.markdown("**Defects by type**")
        defect_fig = px.bar(
            defect_counts,
            x="Defect type",
            y="Defects",
            color="Defects",
            color_continuous_scale="Teal",
            title="Select a defect type",
        )
        defect_event = left.plotly_chart(
            defect_fig,
            width="stretch",
            key="chart_defects",
            on_select="rerun",
            selection_mode=["points", "box", "lasso"],
        )

        station_counts = (
            filtered.groupby("station_id_clean")
            .size()
            .sort_values(ascending=False)
            .rename_axis("Station")
            .rename("Defects")
            .to_frame()
            .reset_index()
        )
        right.markdown("**Defects by station**")
        station_fig = px.bar(
            station_counts,
            x="Station",
            y="Defects",
            color="Defects",
            color_continuous_scale="Blues",
            title="Select a station",
        )
        station_event = right.plotly_chart(
            station_fig,
            width="stretch",
            key="chart_stations",
            on_select="rerun",
            selection_mode=["points", "box", "lasso"],
        )

        dated = pd.DataFrame({
            "inspection_ts": pd.to_datetime(
                filtered["inspection_ts_clean"], errors="coerce"
            ),
            "defect_type": filtered["defect_type_clean"].to_numpy(),
        }).dropna(subset=["inspection_ts"])
        dated["week"] = dated["inspection_ts"].dt.strftime("%G-W%V")
        weekly_counts = (
            dated.groupby("week")
            .size()
            .rename("Defects")
            .to_frame()
            .reset_index()
        )
        st.markdown("**Weekly defect volume**")
        weekly_fig = px.line(
            weekly_counts,
            x="week",
            y="Defects",
            markers=True,
            title="Select one or more weeks",
        )
        weekly_event = st.plotly_chart(
            weekly_fig,
            width="stretch",
            key="chart_weeks",
            on_select="rerun",
            selection_mode=["points", "box", "lasso"],
        )

        selected_defects = {
            str(point["x"]) for point in defect_event.selection.points
        }
        selected_stations = {
            str(point["x"]) for point in station_event.selection.points
        }
        selected_weeks = {
            str(point["x"]) for point in weekly_event.selection.points
        }
        drilled = filtered.copy()
        if selected_defects:
            drilled = drilled[drilled["defect_type_clean"].isin(selected_defects)]
        if selected_stations:
            drilled = drilled[drilled["station_id_clean"].isin(selected_stations)]
        if selected_weeks:
            drilled_week = pd.to_datetime(
                drilled["inspection_ts_clean"], errors="coerce"
            ).dt.strftime("%G-W%V")
            drilled = drilled[drilled_week.isin(selected_weeks)]

        if selected_defects or selected_stations or selected_weeks:
            choices = []
            if selected_defects:
                choices.append(f"defect: {', '.join(sorted(selected_defects))}")
            if selected_stations:
                choices.append(f"station: {', '.join(sorted(selected_stations))}")
            if selected_weeks:
                choices.append(f"week: {', '.join(sorted(selected_weeks))}")
            st.markdown(f"**Chart drill-down:** {' · '.join(choices)}")
            st.caption(f"{len(drilled):,} records match the selected chart marks.")
            st.download_button(
                "Download drill-down records as CSV",
                data=drilled.to_csv(index=False).encode("utf-8"),
                file_name="paintqa_drilldown.csv",
                mime="text/csv",
            )
            st.dataframe(
                drilled[
                    [
                        "record_id",
                        "vin",
                        "inspection_ts_clean",
                        "station_id_clean",
                        "line",
                        "shift_clean",
                        "defect_type_clean",
                        "rework_flag_clean",
                    ]
                ].head(500),
                hide_index=True,
                width="stretch",
            )

        shift_rates = (
            filtered.groupby("shift_clean")["rework_flag_clean"]
            .mean()
            .mul(100)
            .rename_axis("Shift")
            .rename("Rework rate (%)")
            .to_frame()
            .reset_index()
        )
        st.markdown("**Rework rate by shift**")
        shift_fig = px.bar(
            shift_rates,
            x="Shift",
            y="Rework rate (%)",
            color="Rework rate (%)",
            color_continuous_scale="Oranges",
        )
        st.plotly_chart(shift_fig, width="stretch")

with quality:
    st.subheader("Quality gate results")
    reason_counts = (
        result["rejects"]["_reject_reason"]
        .value_counts()
        .rename_axis("Reject reason")
        .rename("Records")
        .to_frame()
        .sort_values("Records", ascending=False)
        .reset_index()
    )
    left, right = st.columns([1, 2])
    left.metric("Rejected records", f"{reject_rows:,}")
    left.dataframe(reason_counts, width="stretch")
    right.markdown("**Rejects by reason**")
    reject_fig = px.bar(
        reason_counts,
        x="Reject reason",
        y="Records",
        color="Records",
        color_continuous_scale="Reds",
        title="Select a reason to inspect quarantined records",
    )
    reject_event = right.plotly_chart(
        reject_fig,
        width="stretch",
        key="chart_rejects",
        on_select="rerun",
        selection_mode=["points", "box", "lasso"],
    )
    selected_reasons = {
        str(point["x"]) for point in reject_event.selection.points
    }
    if selected_reasons:
        reject_detail = result["rejects"][
            result["rejects"]["_reject_reason"].isin(selected_reasons)
        ]
        st.markdown(f"**Quarantined record details — {', '.join(sorted(selected_reasons))}**")
        st.caption(f"{len(reject_detail):,} records match the selected reasons.")
        st.download_button(
            "Download quarantined records as CSV",
            data=reject_detail.to_csv(index=False).encode("utf-8"),
            file_name="paintqa_quarantined_records.csv",
            mime="text/csv",
        )
        st.dataframe(reject_detail.head(500), hide_index=True, width="stretch")

with signals:
    st.subheader("Detected process signals")
    analytics = result["analytics"]
    flagged = analytics["station_defect_lift"].query("flagged").copy()
    spikes = analytics["weekly_trend"].query("spike").copy()
    left, right = st.columns(2)
    left.markdown("**Station / defect concentrations**")
    if flagged.empty:
        left.info("No station concentrations crossed the detection threshold.")
    else:
        lift_fig = px.bar(
            flagged.sort_values("lift", ascending=True),
            x="lift",
            y="station_id",
            color="defect_type",
            orientation="h",
            hover_data=["defects"],
            title="Observed share vs. expected share",
        )
        left.plotly_chart(lift_fig, width="stretch")
    right.markdown("**Weekly defect spikes**")
    if spikes.empty:
        right.info("No weekly spikes crossed the detection threshold.")
    else:
        spike_fig = px.scatter(
            spikes,
            x="iso_week",
            y="ratio",
            color="defect_type",
            symbol="line",
            size="defects",
            hover_data=["defects", "median_week"],
            title="Weekly spikes vs. median",
        )
        right.plotly_chart(spike_fig, width="stretch")

    st.markdown("**Rework by shift vs. plant average**")
    shift_signal_fig = px.bar(
        analytics["shift_rework"],
        x="shift_code",
        y="rework_rate",
        color="uplift_pp",
        hover_data=["defects", "uplift_pp"],
        color_continuous_scale="RdYlGn_r",
        title="Rework rate by shift (color shows uplift in percentage points)",
    )
    st.plotly_chart(shift_signal_fig, width="stretch")

with retrieval:
    st.subheader("Retrieval-ready LLM data")
    chunks = summary["llm_chunks"]
    chunk_metrics = st.columns(3)
    chunk_metrics[0].metric("Eligible chunks", f"{chunks['eligible']:,}")
    chunk_metrics[1].metric("Too short", f"{chunks['dropped_too_short']:,}")
    chunk_metrics[2].metric("Duplicate notes collapsed", f"{chunks['dropped_near_duplicate']:,}")
    st.caption("Only clean records are eligible; each chunk retains vehicle, station, and timestamp provenance.")
    preview = result["chunks"].head(20)
    st.dataframe(preview, hide_index=True, width="stretch")
