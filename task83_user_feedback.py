import streamlit as st
import pandas as pd
import sqlite3
from datetime import datetime

st.set_page_config(page_title="Mobile Price Feedback", page_icon="💬")
st.title("Mobile Price Analysis — User Feedback")
st.write("Rate a prediction, leave a comment, or suggest a corrected price range.")

def connect():
    return sqlite3.connect("feedback.db")

with connect() as conn:
    conn.execute("""CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT,
        rating INTEGER,
        predicted_range TEXT,
        corrected_range TEXT,
        comment TEXT
    )""")

with st.form("feedback_form"):
    rating = st.slider("Rate the prediction (1 = poor, 5 = excellent)", 1, 5, 4)
    predicted = st.selectbox("Model predicted price range", ["Not provided", "0", "1", "2", "3"])
    corrected = st.selectbox("Your suggested range", ["Not provided", "0", "1", "2", "3"])
    comment = st.text_area("Comment (optional)")
    send = st.form_submit_button("Submit feedback")

if send:
    with connect() as conn:
        conn.execute(
            "INSERT INTO feedback (created_at, rating, predicted_range, corrected_range, comment) VALUES (?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), rating, predicted,
             None if corrected == "Not provided" else corrected, comment.strip())
        )
    st.success("Feedback saved successfully.")

st.subheader("Collected feedback")
with connect() as conn:
    df = pd.read_sql_query("SELECT * FROM feedback ORDER BY id DESC", conn)
if df.empty:
    st.info("No feedback received yet.")
else:
    x, y = st.columns(2)
    x.metric("Responses", len(df))
    y.metric("Average rating", f"{df.rating.mean():.1f}/5")
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("Download feedback CSV", df.to_csv(index=False), "feedback.csv", "text/csv")

st.caption("Feedback is collected for manual review. The app does not automatically retrain the model from corrections.")
