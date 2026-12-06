import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Football Injury & Fatigue Analytics",
    page_icon="⚽",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "processed" / "football_player_data.csv"
MODEL_PATH = BASE_DIR / "models" / "injury_prediction_model.pkl"

FEATURES = [
    "workload_7d",
    "fatigue_7d",
    "sleep_quality_7d",
    "fatigue_reports_7d",
    "sleep_reports_7d"
]


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    return df.sort_values(["player_name", "date"])


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not DATA_PATH.exists():
    st.error("Processed dataset not found. Run the data preparation notebook first.")
    st.stop()

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run model training first.")
    st.stop()

df = load_data()
model = load_model()

st.title("Football Injury & Fatigue Analytics")

st.markdown(
    """
    Player monitoring dashboard using the SoccerMon dataset.

    Explore workload, fatigue, sleep quality and experimental
    machine learning scores associated with future injury reports.
    """
)

st.warning(
    "Research prototype only. The ML model is not clinically validated. "
    "Its scores are not calibrated medical injury probabilities."
)

st.divider()

st.sidebar.header("Player Selection")

players = sorted(df["player_name"].unique())

selected_player = st.sidebar.selectbox(
    "Select player",
    players
)

player_df = df[
    df["player_name"] == selected_player
].sort_values("date").copy()

min_date = player_df["date"].min().date()
max_date = player_df["date"].max().date()

selected_dates = st.sidebar.date_input(
    "Select date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(selected_dates) == 2:
    start_date, end_date = selected_dates

    filtered = player_df[
        (player_df["date"].dt.date >= start_date)
        & (player_df["date"].dt.date <= end_date)
    ].copy()
else:
    filtered = player_df.copy()

if filtered.empty:
    st.info("No records available for the selected period.")
    st.stop()

st.header("Player Overview")

latest = filtered.iloc[-1]

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Latest Daily Workload",
    f"{latest['daily_load']:.1f}"
    if pd.notna(latest["daily_load"]) else "N/A"
)

col2.metric(
    "Previous 7-Day Workload",
    f"{latest['workload_7d']:.1f}"
    if pd.notna(latest["workload_7d"]) else "N/A"
)

col3.metric(
    "Previous 7-Day Fatigue",
    f"{latest['fatigue_7d']:.2f}"
    if pd.notna(latest["fatigue_7d"]) else "N/A"
)

col4.metric(
    "Previous 7-Day Sleep Quality",
    f"{latest['sleep_quality_7d']:.2f}"
    if pd.notna(latest["sleep_quality_7d"]) else "N/A"
)

st.divider()

st.header("Training Workload")

workload_chart = filtered.set_index("date")[
    ["daily_load", "workload_7d"]
]

st.line_chart(workload_chart)

st.caption(
    "workload_7d is calculated from the seven previous calendar days."
)

st.header("Fatigue Monitoring")

fatigue_chart = filtered.set_index("date")[
    ["fatigue", "fatigue_7d"]
]

st.line_chart(fatigue_chart)

st.caption(
    "Missing values indicate unavailable reports, not zero fatigue."
)

st.header("Sleep Quality")

sleep_chart = filtered.set_index("date")[
    ["sleep_quality", "sleep_quality_7d"]
]

st.line_chart(sleep_chart)

st.header("Monitoring Coverage")

coverage1, coverage2 = st.columns(2)

coverage1.metric(
    "Previous 7-Day Fatigue Reports",
    f"{latest['fatigue_reports_7d']:.0f}/7"
    if pd.notna(latest["fatigue_reports_7d"]) else "N/A"
)

coverage2.metric(
    "Previous 7-Day Sleep Reports",
    f"{latest['sleep_reports_7d']:.0f}/7"
    if pd.notna(latest["sleep_reports_7d"]) else "N/A"
)


st.divider()

st.header("Experimental Injury Prediction")

st.write(
    "The model estimates a classification score for whether a "
    "new injury-reporting episode may occur within the following "
    "seven days, according to the project's experimental labels."
)

if latest[FEATURES].notna().all():

    X_player = latest[FEATURES].to_frame().T

    model_score = model.predict_proba(X_player)[0, 1]

    st.metric(
        "Model Classification Score",
        f"{model_score:.3f}"
    )

    st.caption(
        "This is an uncalibrated model score, not a validated "
        "injury probability. It should not be used for medical "
        "or training decisions."
    )

else:
    st.info(
        "Insufficient monitoring history to calculate "
        "a model score for this date."
    )


st.divider()

st.header("Player Data")

display_columns = [
    "date",
    "daily_load",
    "fatigue",
    "sleep_quality",
    "workload_7d",
    "fatigue_7d",
    "sleep_quality_7d"
]

st.dataframe(
    filtered[display_columns],
    use_container_width=True
)


st.divider()

st.caption(
    "Football Injury & Fatigue Analytics | "
    "SoccerMon Dataset | Python • Pandas • Scikit-learn • Streamlit"
)