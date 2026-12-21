import streamlit as st
import pandas as pd
import numpy as np
from datetime import date
import plotly.graph_objects as go

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# PAGE CONFIG
st.set_page_config(
    page_title="Dhaka Smart Power",
    page_icon="⚡",
    layout="wide"
)

# CSS DESIGN
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#030b18,#102b49);
    color: white;
}
header, footer {visibility:hidden;}

.block-container {
    max-width:1100px;
    padding-top:2rem;
}

.hero {
    text-align:center;
    padding:25px;
    background:linear-gradient(120deg,#102e50,#075985);
    border:1px solid #2563eb;
    border-radius:22px;
    margin-bottom:25px;
}

.logo {
    font-size:75px;
    color:#facc15;
    text-shadow:0 0 25px #facc15;
}

.hero h1 {
    color:white;
    font-size:35px;
}

.hero p {color:#bfdbfe;}

div[data-testid="stMetric"] {
    background:#102b49;
    padding:20px;
    border:1px solid #2563eb;
    border-radius:15px;
}

div[data-testid="stMetricValue"] {
    color:#38bdf8;
}

.stButton button {
    width:100%;
    background:linear-gradient(90deg,#2563eb,#0284c7);
    color:white;
    border-radius:12px;
    height:50px;
    font-weight:bold;
    border:none;
}

.panel {
    background:#10243b;
    border:1px solid #285078;
    border-radius:16px;
    padding:22px;
    margin:15px 0;
}
</style>
""", unsafe_allow_html=True)


# HEADER
st.markdown("""
<div class="hero">
    <div class="logo">⚡</div>
    <h1>DHAKA SMART POWER</h1>
    <p>Electricity Demand Prediction System</p>
    <p>Machine Learning Based Energy Forecasting</p>
</div>
""", unsafe_allow_html=True)


# DATASET UPLOAD
st.markdown("### 📁 Upload Electricity Dataset")

uploaded = st.file_uploader(
    "Upload Bangladesh Electricity CSV",
    type=["csv"]
)

if uploaded is None:
    st.info("Please upload your electricity dataset.")
    st.stop()


# LOAD CSV
try:
    df = pd.read_csv(uploaded)
    df.columns = df.columns.str.strip()
except Exception as e:
    st.error(f"CSV Error: {e}")
    st.stop()


# COLUMN DETECTION
date_cols = [
    c for c in df.columns
    if c.lower() in ["date", "datetime", "timestamp"]
]

if not date_cols:
    st.error("Date column not found!")
    st.stop()

target_name = "Max. Demand at eve. peak (Generation end)"

if target_name not in df.columns:
    st.error("Electricity demand column not found!")
    st.write(df.columns.tolist())
    st.stop()

date_col = date_cols[0]

df[date_col] = pd.to_datetime(
    df[date_col],
    errors="coerce",
    dayfirst=True
)

df[target_name] = pd.to_numeric(
    df[target_name],
    errors="coerce"
)

df = df.dropna(subset=[date_col, target_name])
df = df.sort_values(date_col).reset_index(drop=True)

if len(df) < 10:
    st.error("Not enough valid records.")
    st.stop()


# FEATURE ENGINEERING
def create_features(dates):

    dates = pd.DatetimeIndex(dates)

    return pd.DataFrame({
        "year": dates.year,
        "month": dates.month,
        "day": dates.day,
        "dayofweek": dates.dayofweek,
        "dayofyear": dates.dayofyear,
        "month_sin": np.sin(2*np.pi*dates.month/12),
        "month_cos": np.cos(2*np.pi*dates.month/12),
        "weekday_sin": np.sin(2*np.pi*dates.dayofweek/7),
        "weekday_cos": np.cos(2*np.pi*dates.dayofweek/7)
    })


X = create_features(df[date_col])
y = df[target_name]

# CHRONOLOGICAL TRAIN TEST SPLIT
split = int(len(df) * 0.8)

if split < 2 or split >= len(df):
    st.error("Insufficient data.")
    st.stop()

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]


# TRAIN MODEL
@st.cache_resource
def train_model(X_train, y_train):

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    return model


with st.spinner("⚡ Training Prediction Model..."):
    model = train_model(X_train, y_train)

test_predictions = model.predict(X_test)

r2 = r2_score(y_test, test_predictions)
mae = mean_absolute_error(y_test, test_predictions)


# DATE SELECTION
st.markdown("""
<div class="panel">
<h2 style="text-align:center;">⚡ Predict Electricity Demand</h2>
<p style="text-align:center;">
Select any date in 2026 to estimate electricity demand.
</p>
</div>
""", unsafe_allow_html=True)

selected_date = st.date_input(
    "📅 Select Prediction Date",
    value=date(2026, 12, 21),
    min_value=date(2026, 1, 1),
    max_value=date(2026, 12, 31)
)


# PREDICTION BUTTON
if st.button("⚡ PREDICT ELECTRICITY DEMAND"):

    input_features = create_features([selected_date])

    prediction = float(model.predict(input_features)[0])

    st.markdown("## 🎯 Prediction Result")

    c1, c2 = st.columns(2)

    c1.metric(
        "Predicted Demand",
        f"{prediction:,.2f} MW"
    )

    # Actual data check
    actual_rows = df[
        df[date_col].dt.date == selected_date
    ]

    if not actual_rows.empty:
        actual = float(actual_rows[target_name].mean())

        c2.metric(
            "Actual Demand",
            f"{actual:,.2f} MW"
        )
    else:
        c2.metric(
            "Actual Demand",
            "Not Available"
        )

    st.success(
        f"Prediction completed for {selected_date.strftime('%d-%m-%Y')}"
    )

    st.caption(
        "Forecast is based on date features and historical data. "
        "It is an estimate, not a guaranteed actual demand."
    )

    # GRAPH
    st.markdown("### 📈 Demand Prediction Graph")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df[date_col],
        y=df[target_name],
        mode="lines",
        name="Historical Demand",
        line=dict(color="#38bdf8", width=2)
    ))

    fig.add_trace(go.Scatter(
        x=[pd.Timestamp(selected_date)],
        y=[prediction],
        mode="markers",
        name="Predicted Demand",
        marker=dict(
            color="#facc15",
            size=15,
            symbol="star"
        )
    ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#10243b",
        plot_bgcolor="#10243b",
        xaxis_title="Date",
        yaxis_title="Demand (MW)",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    # DOWNLOAD
    result = pd.DataFrame({
        "Date": [selected_date],
        "Predicted Demand MW": [prediction]
    })

    st.download_button(
        "⬇ Download Prediction CSV",
        result.to_csv(index=False).encode("utf-8"),
        "dhaka_electricity_prediction.csv",
        "text/csv"
    )


# MODEL PERFORMANCE
st.markdown("---")
st.markdown("## 🤖 MODEL PERFORMANCE")

a, b, c = st.columns(3)

a.metric("R² Score", f"{r2:.4f}")
b.metric("MAE", f"{mae:,.2f}")
c.metric("Training Records", f"{len(X_train):,}")


# FOOTER
st.markdown("""
<div style="text-align:center;padding:30px;color:#8baac8;">
⚡ DHAKA SMART POWER<br>
Bangladesh Electricity Demand Prediction Project
</div>
""", unsafe_allow_html=True)