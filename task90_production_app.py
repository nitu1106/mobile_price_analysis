
import streamlit as st
import pandas as pd
import sqlite3
import logging
import time
import uuid

from pathlib import Path
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Mobile Price Analysis",
    page_icon="📱",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "train.csv"
DB_FILE = BASE_DIR / "usage_analytics.db"
LOG_FILE = BASE_DIR / "production_app.log"

# Create a unique session ID for each browser session
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())


# --------------------------------------------------
# 2. LOGGING CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True
)

logger = logging.getLogger("mobile_price_app")


# --------------------------------------------------
# 3. DATABASE SETUP
# --------------------------------------------------

def create_database():

    connection = sqlite3.connect(DB_FILE)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS prediction_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            session_id TEXT,
            predicted_category INTEGER,
            prediction_seconds REAL,
            status TEXT,
            error_message TEXT
        )
    """)

    connection.commit()
    connection.close()


def record_event(
    session_id,
    predicted_category=None,
    prediction_seconds=None,
    status="SUCCESS",
    error_message=None
):

    connection = sqlite3.connect(DB_FILE)

    connection.execute("""
        INSERT INTO prediction_events
        (
            created_at,
            session_id,
            predicted_category,
            prediction_seconds,
            status,
            error_message
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(timespec="seconds"),
        session_id,
        predicted_category,
        prediction_seconds,
        status,
        error_message
    ))

    connection.commit()
    connection.close()


def get_analytics():

    connection = sqlite3.connect(DB_FILE)

    total = pd.read_sql_query("""
        SELECT COUNT(*) AS total
        FROM prediction_events
    """, connection)

    successful = pd.read_sql_query("""
        SELECT COUNT(*) AS total
        FROM prediction_events
        WHERE status = 'SUCCESS'
    """, connection)

    errors = pd.read_sql_query("""
        SELECT COUNT(*) AS total
        FROM prediction_events
        WHERE status = 'ERROR'
    """, connection)

    average_time = pd.read_sql_query("""
        SELECT AVG(prediction_seconds) AS average
        FROM prediction_events
        WHERE status = 'SUCCESS'
    """, connection)

    recent = pd.read_sql_query("""
        SELECT created_at, predicted_category,
               prediction_seconds, status
        FROM prediction_events
        ORDER BY id DESC
        LIMIT 10
    """, connection)

    connection.close()

    return total, successful, errors, average_time, recent


# --------------------------------------------------
# 4. LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "train.csv was not found in the project folder."
        )

    data = pd.read_csv(DATA_FILE)

    if "price_range" not in data.columns:
        raise ValueError(
            "The dataset must contain a price_range column."
        )

    # Remove optional ID column
    if "id" in data.columns:
        data = data.drop(columns=["id"])

    # Keep numeric input columns
    data = data.select_dtypes(include=["number"])

    if "price_range" not in data.columns:
        raise ValueError("price_range must be numeric.")

    data = data.dropna(subset=["price_range"])

    if data.empty:
        raise ValueError("The dataset has no usable records.")

    return data


# --------------------------------------------------
# 5. TRAIN MACHINE LEARNING MODEL
# --------------------------------------------------

@st.cache_resource
def train_model(data):

    X = data.drop(columns=["price_range"])
    y = data["price_range"]

    if X.empty:
        raise ValueError("No numeric input features were found.")

    if y.nunique() < 2:
        raise ValueError("At least two target categories are required.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            n_jobs=-1
        ))
    ])

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, training_time, list(X.columns)


# --------------------------------------------------
# 6. START APPLICATION
# --------------------------------------------------

try:

    create_database()

    logger.info("Application started")

    st.title("📱 Mobile Price Analysis")
    st.write(
        "Predict a mobile phone's price category "
        "using its technical specifications."
    )

    data = load_data()

    model, accuracy, training_time, features = train_model(data)

    st.success("Dataset loaded and model is ready.")

except Exception as error:

    logger.exception("Application startup failed")

    st.error(f"Application could not start: {error}")

    st.stop()


# --------------------------------------------------
# 7. MODEL INFORMATION
# --------------------------------------------------

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Training Time", f"{training_time:.3f} seconds")
col3.metric("Dataset Records", len(data))

st.caption(
    "Accuracy is calculated on a held-out test set. "
    "The model is trained when its cached data changes."
)

st.divider()


# --------------------------------------------------
# 8. USER INPUT AND PREDICTION
# --------------------------------------------------

st.subheader("Enter Mobile Specifications")

st.write("Provide the technical details of the mobile phone.")

with st.form("prediction_form"):

    user_values = {}

    columns = st.columns(2)

    for index, feature in enumerate(features):

        minimum = float(data[feature].min())
        maximum = float(data[feature].max())
        default = float(data[feature].median())

        # Avoid identical minimum and maximum values
        if minimum == maximum:
            minimum -= 1
            maximum += 1

        with columns[index % 2]:

            user_values[feature] = st.number_input(
                label=feature.replace("_", " ").title(),
                min_value=minimum,
                max_value=maximum,
                value=min(max(default, minimum), maximum),
                key=f"input_{feature}"
            )

    submit = st.form_submit_button("Predict Price Category")


if submit:

    try:

        input_data = pd.DataFrame(
            [user_values],
            columns=features
        )

        start_time = time.perf_counter()

        prediction = model.predict(input_data)[0]

        prediction_time = time.perf_counter() - start_time

        predicted_category = int(prediction)

        record_event(
            session_id=st.session_state.session_id,
            predicted_category=predicted_category,
            prediction_seconds=prediction_time,
            status="SUCCESS"
        )

        logger.info(
            "Prediction successful: category=%s, time=%.6f seconds",
            predicted_category,
            prediction_time
        )

        st.success(
            f"Predicted Mobile Price Category: {predicted_category}"
        )

        st.info(
            f"Prediction completed in {prediction_time:.6f} seconds."
        )

    except Exception as error:

        logger.exception("Prediction failed")

        try:
            record_event(
                session_id=st.session_state.session_id,
                status="ERROR",
                error_message=str(error)
            )
        except Exception:
            logger.exception("Could not save prediction error to database")

        st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# 9. MONITORING DASHBOARD
# --------------------------------------------------

st.divider()

st.subheader("📊 Application Monitoring Dashboard")

try:

    total, successful, errors, average_time, recent = get_analytics()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Predictions",
        int(total.iloc[0]["total"])
    )

    col2.metric(
        "Successful Predictions",
        int(successful.iloc[0]["total"])
    )

    col3.metric(
        "Recorded Errors",
        int(errors.iloc[0]["total"])
    )

    avg = average_time.iloc[0]["average"]

    col4.metric(
        "Average Prediction Time",
        f"{avg:.6f} sec" if pd.notna(avg) else "N/A"
    )

    st.write("Recent Prediction Activity")

    st.dataframe(recent, use_container_width=True)

except Exception as error:

    logger.exception("Monitoring dashboard failed")

    st.warning(f"Monitoring information unavailable: {error}")


# --------------------------------------------------
# 10. LOG FILE INFORMATION
# --------------------------------------------------

st.divider()

st.subheader("Application Logs")

if LOG_FILE.exists():

    with open(LOG_FILE, "r", encoding="utf-8") as file:
        log_lines = file.readlines()

    st.code(
        "".join(log_lines[-15:]) or "No log entries yet.",
        language="text"
    )

else:

    st.info("No log file has been created yet.")


st.caption(
    "Mobile Price Analysis | Production Monitoring Demo"
)
