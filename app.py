from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
DOWNLOADS_DIR = PROJECT_DIR.parent
HISTORY_PATH = DOWNLOADS_DIR / "DAM_Market_Combined_Cleaned_updated_with_Snapshot10.xlsx"
FORECAST_PATH = DOWNLOADS_DIR / "Power_Trading_7_Day_Forecast.csv"
PIPELINE_PATH = DOWNLOADS_DIR / "power_training_pipeline.pkl"
MLFLOW_DB_PATH = DOWNLOADS_DIR / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
EXPERIMENT_NAME = "Power Trading Forecasting"
MODEL_RUN_ID = "b46476c4b3ab4952887b23bbfc31f044"

DATE_COLUMN = "Date"
MCP_COLUMN = "MCP (Rs/MWh) *"
FORECAST_COLUMN = "Predicted_MCP"
LEGACY_FORECAST_COLUMN = "Predicted_Daily_Average_MCP_Rs_per_MWh"

MODEL_RESULTS = pd.DataFrame(
    [
        {
            "Model": "Extra Trees",
            "MAE": 292.114200,
            "RMSE": 432.554691,
            "R-squared": 0.834149,
            "MAPE (%)": 4.340918,
        },
        {
            "Model": "Random Forest",
            "MAE": 419.496278,
            "RMSE": 586.174229,
            "R-squared": 0.695429,
            "MAPE (%)": 6.592594,
        },
        {
            "Model": "Gradient Boosting",
            "MAE": 417.795523,
            "RMSE": 617.099807,
            "R-squared": 0.662444,
            "MAPE (%)": 6.595591,
        },
        {
            "Model": "Linear Regression",
            "MAE": 593.952453,
            "RMSE": 798.540574,
            "R-squared": 0.434765,
            "MAPE (%)": 9.498803,
        },
    ]
)

CV_RESULTS = pd.DataFrame(
    [
        {
            "Model": "Random Forest",
            "Mean CV MAE": 919.145947,
            "Mean CV RMSE": 1172.921118,
            "Mean CV R-squared": -5.062470,
        },
        {
            "Model": "Extra Trees",
            "Mean CV MAE": 871.389867,
            "Mean CV RMSE": 1195.468955,
            "Mean CV R-squared": -2.618932,
        },
        {
            "Model": "Linear Regression",
            "Mean CV MAE": 1000.352065,
            "Mean CV RMSE": 1228.979273,
            "Mean CV R-squared": -1.825817,
        },
        {
            "Model": "Gradient Boosting",
            "Mean CV MAE": 1132.046045,
            "Mean CV RMSE": 1474.190998,
            "Mean CV R-squared": -16.670535,
        },
    ]
)

st.set_page_config(
    page_title="Power Trading Forecasting Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f5f8fc; }
    [data-testid="stHeader"] { background: rgba(0,0,0,0); }
    .hero {
        padding: 1.4rem 1.7rem;
        border-radius: 16px;
        color: white;
        background: linear-gradient(115deg, #12355b 0%, #176b87 100%);
        margin-bottom: 1.1rem;
    }
    .hero h1 { margin: 0; font-size: 2rem; }
    .hero p { margin: .45rem 0 0 0; color: #e4f2fb; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e3eaf2;
        padding: 14px 16px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(16, 42, 67, .04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_historical_daily(path_string: str) -> pd.DataFrame:
    source_path = Path(path_string)
    if not source_path.is_file():
        raise FileNotFoundError(f"Historical Excel dataset not found: {source_path}")

    frame = pd.read_excel(source_path)
    missing = {DATE_COLUMN, MCP_COLUMN} - set(frame.columns)
    if missing:
        raise KeyError(f"Excel dataset is missing required columns: {sorted(missing)}")

    frame = frame[[DATE_COLUMN, MCP_COLUMN]].copy()
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    frame[MCP_COLUMN] = pd.to_numeric(frame[MCP_COLUMN], errors="coerce")
    frame = frame.dropna(subset=[DATE_COLUMN, MCP_COLUMN])
    if frame.empty:
        raise ValueError("No valid dated MCP observations were found in the Excel file.")

    daily = (
        frame.assign(Date=frame[DATE_COLUMN].dt.normalize())
        .groupby("Date", as_index=False)[MCP_COLUMN]
        .mean()
        .rename(columns={MCP_COLUMN: "Daily Average MCP"})
        .sort_values("Date")
        .reset_index(drop=True)
    )
    return daily


@st.cache_data(show_spinner=False)
def load_forecast(path_string: str, file_mtime_ns: int | None) -> pd.DataFrame:
    source_path = Path(path_string)
    if not source_path.is_file():
        raise FileNotFoundError(f"Forecast CSV not found: {source_path}")

    frame = pd.read_csv(source_path)
    available_forecast_columns = [
        column
        for column in (FORECAST_COLUMN, LEGACY_FORECAST_COLUMN)
        if column in frame.columns
    ]
    if not available_forecast_columns:
        raise KeyError(
            "Forecast CSV is missing the predicted MCP column. "
            f"Expected '{FORECAST_COLUMN}' or '{LEGACY_FORECAST_COLUMN}'."
        )

    forecast_column = available_forecast_columns[0]
    missing = {DATE_COLUMN} - set(frame.columns)
    if missing:
        raise KeyError(f"Forecast CSV is missing required columns: {sorted(missing)}")

    metadata_columns = [
        column for column in ("Generated_At", "Model_Name")
        if column in frame.columns
    ]
    frame = frame[[DATE_COLUMN, forecast_column, *metadata_columns]].copy()
    frame = frame.rename(columns={forecast_column: FORECAST_COLUMN})
    frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    frame[FORECAST_COLUMN] = pd.to_numeric(frame[FORECAST_COLUMN], errors="coerce")
    if frame[DATE_COLUMN].isna().any():
        raise ValueError("Forecast CSV contains an invalid forecast date.")
    if frame[FORECAST_COLUMN].isna().any():
        raise ValueError("Forecast CSV contains a missing or invalid MCP prediction.")
    frame = frame.sort_values(DATE_COLUMN).reset_index(drop=True)
    if len(frame) != 7:
        raise ValueError(f"Expected 7 forecast rows; found {len(frame)}.")
    if frame[DATE_COLUMN].duplicated().any():
        raise ValueError("Forecast CSV contains duplicate dates.")
    expected_dates = pd.date_range(frame[DATE_COLUMN].iloc[0], periods=7, freq="D")
    if not frame[DATE_COLUMN].tolist() == list(expected_dates):
        raise ValueError("Forecast CSV dates must be seven consecutive days.")
    return frame


@st.cache_data(show_spinner=False)
def load_mlflow_run(tracking_uri: str, run_id: str) -> dict:
    if not Path(MLFLOW_DB_PATH).is_file():
        raise FileNotFoundError(f"MLflow database not found: {MLFLOW_DB_PATH}")

    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    artifacts = []

    def collect_artifacts(parent_path: str = "") -> None:
        for item in client.list_artifacts(run_id, parent_path or None):
            artifacts.append(item.path)
            if item.is_dir:
                collect_artifacts(item.path)

    collect_artifacts()
    return {
        "run_id": run.info.run_id,
        "status": run.info.status,
        "experiment_name": experiment.name if experiment else "Unknown",
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
        "artifacts": artifacts,
    }


st.sidebar.title("⚡ Power Forecast")
st.sidebar.caption("IEX market data · Daily MCP")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Historical MCP", "7-Day Forecast", "Model & Tracking"],
)

st.sidebar.divider()
st.sidebar.subheader("Project information")
st.sidebar.write("**Selected model:** Extra Trees")
st.sidebar.write("**Forecast horizon:** 7 consecutive days")
st.sidebar.write("**Experiment:** Power Trading Forecasting")
st.sidebar.caption("Automated ingestion and deployment are future enhancements.")

st.markdown(
    """
    <div class="hero">
      <h1>Power Trading Forecasting Dashboard</h1>
      <p>Historical Indian Energy Exchange market prices, model results, and the saved recursive forecast.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    history = load_historical_daily(str(HISTORY_PATH))
except Exception as exc:
    st.error(f"Could not load historical IEX data: {exc}")
    st.info(f"Expected file: {HISTORY_PATH}")
    st.stop()

try:
    forecast_mtime_ns = (
        FORECAST_PATH.stat().st_mtime_ns if FORECAST_PATH.is_file() else None
    )
    forecast = load_forecast(str(FORECAST_PATH), forecast_mtime_ns)
except Exception as exc:
    st.error(f"Could not load the saved 7-day forecast: {exc}")
    st.info(f"Expected file: {FORECAST_PATH}")
    st.stop()

if "Generated_At" in forecast.columns and "Model_Name" in forecast.columns:
    generated_at = forecast["Generated_At"].iloc[0]
    model_name = forecast["Model_Name"].iloc[0]
    st.caption(f"Latest MCP forecast generated: {generated_at} · Model: {model_name}")

latest_market_date = history[DATE_COLUMN].max()
expected_first_forecast_date = latest_market_date + pd.Timedelta(days=1)
if forecast[DATE_COLUMN].iloc[0] != expected_first_forecast_date:
    st.warning(
        "The forecast dates do not begin immediately after the latest "
        f"historical observation ({latest_market_date:%Y-%m-%d})."
    )

if latest_market_date < pd.Timestamp.now().normalize() - pd.Timedelta(days=1):
    st.warning(
        f"The master dataset currently ends on {latest_market_date:%Y-%m-%d}. "
        "These forecast dates follow the latest available data but are not a "
        "current 7-day outlook. Ingest recent market data before using them "
        "for current decisions."
    )

if page == "Overview":
    st.subheader("Project overview")
    st.write(
        "The existing workflow cleans and merges IEX market data, calculates "
        "daily average MCP, engineers calendar and lag features, compares "
        "regression models, and records the selected Extra Trees pipeline "
        "and forecast outputs."
    )

    latest_mcp = history.iloc[-1]
    first_forecast = forecast.iloc[0]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Historical days", f"{len(history):,}")
    col2.metric("Latest historical MCP", f"₹{latest_mcp['Daily Average MCP']:,.2f}/MWh")
    col3.metric("Latest MCP date", latest_mcp["Date"].strftime("%d %b %Y"))
    col4.metric(
        "First saved forecast",
        f"₹{first_forecast[FORECAST_COLUMN]:,.2f}/MWh",
        first_forecast[DATE_COLUMN].strftime("%d %b %Y"),
    )

    st.subheader("Selected model performance")
    extra_trees_metrics = MODEL_RESULTS.loc[
        MODEL_RESULTS["Model"] == "Extra Trees"
    ].iloc[0]
    metric_mae, metric_rmse, metric_r2 = st.columns(3)
    metric_mae.metric("Test MAE", f"{extra_trees_metrics['MAE']:,.2f}")
    metric_rmse.metric("Test RMSE", f"{extra_trees_metrics['RMSE']:,.2f}")
    metric_r2.metric("Test R-squared", f"{extra_trees_metrics['R-squared']:.4f}")
    st.caption(
        "Values are the recorded Extra Trees chronological test results. "
        "The separate expanding-window cross-validation results are shown under Model & Tracking."
    )

    st.subheader("Historical daily average MCP")
    st.line_chart(history.set_index("Date")[["Daily Average MCP"]], height=340)
    st.caption(
        f"Source: {HISTORY_PATH.name} · {history['Date'].min():%d %b %Y} to "
        f"{history['Date'].max():%d %b %Y}. Daily means are calculated from "
        f"`{MCP_COLUMN}`."
    )

    st.subheader("Saved 7-day forecast")
    forecast_display = forecast.rename(
        columns={
            DATE_COLUMN: "Forecast Date",
            FORECAST_COLUMN: "Predicted Daily Average MCP (Rs/MWh)",
        }
    )[["Forecast Date", "Predicted Daily Average MCP (Rs/MWh)"]]
    st.dataframe(
        forecast_display.style.format(
            {"Predicted Daily Average MCP (Rs/MWh)": "₹{:,.2f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

elif page == "Historical MCP":
    st.subheader("Historical daily average MCP")
    min_date = history["Date"].min().date()
    max_date = history["Date"].max().date()
    selected_dates = st.date_input(
        "Filter historical date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
        filtered_history = history[
            history["Date"].dt.date.between(start_date, end_date)
        ]
    else:
        filtered_history = history

    if filtered_history.empty:
        st.info("No historical MCP rows fall within this date range.")
    else:
        st.line_chart(
            filtered_history.set_index("Date")[["Daily Average MCP"]],
            height=440,
        )
        st.dataframe(
            filtered_history.style.format({"Daily Average MCP": "₹{:,.2f}"}),
            use_container_width=True,
            hide_index=True,
        )
    st.caption(f"Workbook field: `{MCP_COLUMN}`")

elif page == "7-Day Forecast":
    st.subheader("Next 7 days — saved forecast")
    forecast_display = forecast.rename(
        columns={
            DATE_COLUMN: "Forecast Date",
            FORECAST_COLUMN: "Predicted Daily Average MCP (Rs/MWh)",
        }
    )[["Forecast Date", "Predicted Daily Average MCP (Rs/MWh)"]]
    st.dataframe(
        forecast_display.style.format(
            {"Predicted Daily Average MCP (Rs/MWh)": "₹{:,.2f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Download the existing forecast CSV",
        data=FORECAST_PATH.read_bytes(),
        file_name=FORECAST_PATH.name,
        mime="text/csv",
        type="primary",
    )

    st.subheader("Historical MCP and saved forecast values")
    history_days = st.slider(
        "Show recent historical days",
        min_value=7,
        max_value=min(90, len(history)),
        value=min(30, len(history)),
        step=1,
    )
    recent = history.tail(history_days)

    fig, axis_mcp = plt.subplots(figsize=(12, 5))
    axis_forecast = axis_mcp.twinx()
    axis_mcp.plot(
        recent["Date"],
        recent["Daily Average MCP"],
        color="#176B87",
        marker="o",
        markersize=3,
        linewidth=2,
        label="Historical daily MCP",
    )
    axis_forecast.plot(
        forecast[DATE_COLUMN],
        forecast[FORECAST_COLUMN],
        color="#D97706",
        marker="o",
        linestyle="--",
        linewidth=2.2,
        label="7-day forecast MCP",
    )
    axis_mcp.set_ylabel("Historical MCP (Rs/MWh)", color="#176B87")
    axis_forecast.set_ylabel("Forecast MCP (Rs/MWh)", color="#B45309")
    axis_mcp.set_xlabel("Date")
    axis_mcp.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axis_mcp.grid(True, alpha=0.25)
    axis_mcp.set_title("Historical MCP and 7-day MCP forecast")
    lines1, labels1 = axis_mcp.get_legend_handles_labels()
    lines2, labels2 = axis_forecast.get_legend_handles_labels()
    axis_mcp.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


elif page == "Model & Tracking":
    st.subheader("Model evaluation — existing notebook results")
    st.caption(
        "Four model results are present in the notebook output. No fifth model "
        "result is available, so none is fabricated."
    )
    st.dataframe(
        MODEL_RESULTS.style.format(
            {
                "MAE": "{:,.3f}",
                "RMSE": "{:,.3f}",
                "R-squared": "{:.4f}",
                "MAPE (%)": "{:.3f}%",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.info(
        "Extra Trees was selected from the recorded chronological test comparison. "
        "The separate expanding-window cross-validation output ranked Random "
        "Forest lowest by mean RMSE; these validation results differ."
    )

    with st.expander("Expanding-window cross-validation results"):
        st.dataframe(
            CV_RESULTS.style.format(
                {
                    "Mean CV MAE": "{:,.3f}",
                    "Mean CV RMSE": "{:,.3f}",
                    "Mean CV R-squared": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "These values are the recorded five-split expanding-window CV means "
            "from training data only."
        )

    st.subheader("Selected Extra Trees pipeline")
    model_col, file_col = st.columns(2)
    model_col.markdown("**Model:** ExtraTreesRegressor")
    model_col.markdown("**Pipeline:** Scikit-learn Pipeline")
    model_col.markdown("**Training features:** calendar, lag, and rolling features")
    if PIPELINE_PATH.is_file():
        file_col.success("Saved pipeline file is present.")
        file_col.code(str(PIPELINE_PATH), language=None)
        file_col.caption(f"File size: {PIPELINE_PATH.stat().st_size:,} bytes")
    else:
        file_col.error(f"Pipeline file not found: {PIPELINE_PATH}")

    st.subheader("MLflow experiment tracking")
    try:
        tracking = load_mlflow_run(MLFLOW_TRACKING_URI, MODEL_RUN_ID)
        info1, info2, info3 = st.columns(3)
        info1.metric("Experiment", tracking["experiment_name"])
        info2.metric("Run status", tracking["status"])
        info3.metric("Run ID", tracking["run_id"][:12] + "…")
        st.code(tracking["run_id"], language=None)
        st.write("**Logged parameters**")
        st.json(tracking["params"])
        st.write("**Logged metrics**")
        st.json(tracking["metrics"])
        st.write("**Logged artifacts**")
        if tracking["artifacts"]:
            st.write(tracking["artifacts"])
        else:
            st.info("No artifacts were listed for this run.")
    except Exception as exc:
        st.error(f"Could not read the saved MLflow experiment: {exc}")
        st.caption(f"Configured tracking database: {MLFLOW_DB_PATH}")

st.sidebar.divider()
st.sidebar.caption("Automated ingestion and dashboard deployment remain future work.")
