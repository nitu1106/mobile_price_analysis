import logging
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Save app events in a local log file.
logging.basicConfig(
    filename="mobile_price_app.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Mobile Price Monitoring",
    page_icon="📈",
    layout="wide"
)

st.title("Mobile Price Analysis - Performance Monitoring")


@st.cache_data
def load_data():
    start = time.perf_counter()
    data = pd.read_csv("train.csv")
    elapsed = time.perf_counter() - start

    logger.info("Data loaded: %s rows, %.4f seconds", len(data), elapsed)
    return data, elapsed


@st.cache_resource
def train_model():
    data, _ = load_data()

    X = data.drop(columns=["price_range", "id"], errors="ignore")
    y = data["price_range"]

    start = time.perf_counter()

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)

    elapsed = time.perf_counter() - start
    logger.info("Model trained in %.4f seconds", elapsed)

    return model, list(X.columns), elapsed


try:
    data, load_time = load_data()
    model, features, training_time = train_model()
except Exception as error:
    logger.exception("Application setup failed")
    st.error(f"Could not load data or train the model: {error}")
    st.stop()


X = data.drop(columns=["price_range", "id"], errors="ignore")
y = data["price_range"]

start = time.perf_counter()
predictions = model.predict(X)
prediction_time = time.perf_counter() - start

accuracy = accuracy_score(y, predictions)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset rows", len(data))
col2.metric("Data loading time", f"{load_time:.4f} sec")
col3.metric("Training time", f"{training_time:.3f} sec")
col4.metric("Training-data accuracy", f"{accuracy:.3f}")

st.caption(
    "Training-data accuracy is only a basic diagnostic. "
    "It does not show how well the model performs on unseen data."
)

st.metric(
    "Prediction time for full dataset",
    f"{prediction_time:.4f} sec"
)

st.subheader("Try a prediction")

with st.form("prediction_form"):
    values = {}
    columns = st.columns(2)

    for i, feature in enumerate(features):
        minimum = float(data[feature].min())
        maximum = float(data[feature].max())
        default = float(data[feature].median())

        with columns[i % 2]:
            if data[feature].nunique() <= 2:
                values[feature] = st.selectbox(
                    feature,
                    sorted(data[feature].unique().tolist())
                )
            else:
                values[feature] = st.number_input(
                    feature,
                    min_value=minimum,
                    max_value=maximum,
                    value=default
                )

    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([values], columns=features)

    start = time.perf_counter()
    result = int(model.predict(row)[0])
    elapsed = time.perf_counter() - start

    logger.info(
        "Prediction completed: result=%s, time=%.6f seconds",
        result,
        elapsed
    )

    st.success(f"Predicted price range: {result}")
    st.metric("Prediction latency", f"{elapsed * 1000:.2f} ms")


st.subheader("Recent log entries")

log_file = Path("mobile_price_app.log")

if log_file.exists():
    log_lines = log_file.read_text(
        encoding="utf-8",
        errors="replace"
    ).splitlines()

    st.code("\n".join(log_lines[-30:]) or "Log file is empty.")
else:
    st.info("The log file will appear after the app records an event.")

st.info(
    "This is a basic local monitoring example, not a complete "
    "cloud monitoring or cost-tracking system."
)