import streamlit as st
import pandas as pd
import time
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Fast Mobile Price Analysis", page_icon="⚡", layout="wide")
st.title("Mobile Price Analysis — Performance and Caching")
st.write("This app demonstrates Streamlit caching for data and model reuse.")

@st.cache_data
def load_data():
    return pd.read_csv("train.csv")

@st.cache_resource
def train_model():
    data = load_data()
    X = data.drop(columns=["price_range", "id"], errors="ignore")
    y = data["price_range"]
    model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    model.fit(X, y)
    return model, list(X.columns), data

try:
    data = load_data()
    model, features, data = train_model()
except Exception as e:
    st.error(f"Could not load train.csv or train model: {e}")
    st.stop()

st.success("Dataset and model are loaded. Cached results are reused when the app reruns.")
st.caption("Tip: changing an input reruns Streamlit, but cached data/model loading is not repeated.")

with st.sidebar:
    st.header("Mobile specifications")
    values = {}
    for feature in features:
        low = float(data[feature].min())
        high = float(data[feature].max())
        default = float(data[feature].median())
        if data[feature].nunique() <= 2:
            values[feature] = st.selectbox(feature, sorted(data[feature].unique().tolist()))
        else:
            values[feature] = st.slider(feature, low, high, default)

row = pd.DataFrame([values], columns=features)
prediction = model.predict(row)[0]
st.metric("Predicted price range", int(prediction))

if st.button("Show dataset summary"):
    st.dataframe(data.describe().T, use_container_width=True)

st.subheader("Performance notes")
st.markdown("""
- `@st.cache_data` caches the CSV data.
- `@st.cache_resource` caches the trained model.
- `n_jobs=-1` lets Random Forest use available CPU cores during training.
- The app avoids retraining the model on every widget change.
""")
