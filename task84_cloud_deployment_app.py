import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

#deploy using streamlit community cloud
#  https://share.streamlit.io/

st.set_page_config(page_title="Mobile Price Prediction", page_icon="📱", layout="wide")
st.title("Mobile Price Prediction — Cloud App")

@st.cache_data
def load_data():
    return pd.read_csv("train.csv")

@st.cache_resource
def get_model():
    df = load_data()
    X = df.drop(columns=["price_range", "id"], errors="ignore")
    y = df["price_range"]
    model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    model.fit(X, y)
    return model, list(X.columns), df

try:
    model, features, data = get_model()
except Exception as e:
    st.error(f"Could not load model. Ensure train.csv is in the repository. Details: {e}")
    st.stop()

with st.form("prediction"):
    values = {}
    cols = st.columns(2)
    for i, f in enumerate(features):
        lo, hi, default = float(data[f].min()), float(data[f].max()), float(data[f].median())
        with cols[i % 2]:
            if data[f].nunique() <= 2:
                values[f] = st.selectbox(f, sorted(data[f].unique().tolist()))
            else:
                values[f] = st.number_input(f, min_value=lo, max_value=hi, value=default)
    submit = st.form_submit_button("Predict price range")

if submit:
    row = pd.DataFrame([values], columns=features)
    pred = int(model.predict(row)[0])
    st.success(f"Predicted price range: {pred}")
    st.bar_chart(pd.DataFrame({"Probability": model.predict_proba(row)[0]}, index=model.classes_))

st.info("This app is ready to be deployed from a GitHub repository using Streamlit Community Cloud.")


#https://mobilepriceanalysis-7tfchejfhvbhxkgbssxnxp.streamlit.app/        -> link for app

