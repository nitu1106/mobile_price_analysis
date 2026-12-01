import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Mobile Price Dashboard", page_icon="📊", layout="wide")
st.title("Mobile Price Analysis Dashboard")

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
    st.error(f"Check train.csv: {e}")
    st.stop()

with st.sidebar:
    st.header("Filters")
    classes = sorted(data.price_range.dropna().unique().tolist())
    selected = st.multiselect("Price ranges", classes, default=classes)
    numeric = [c for c in data.select_dtypes("number").columns if c not in ["id", "price_range"]]
    feature = st.selectbox("Filter feature", numeric)
    bounds = st.slider("Feature range", float(data[feature].min()), float(data[feature].max()),
                       (float(data[feature].min()), float(data[feature].max())))

filtered = data[data.price_range.isin(selected) & data[feature].between(*bounds)]
a, b, c = st.columns(3)
a.metric("Filtered rows", len(filtered))
b.metric("Features", len(features))
c.metric("Price classes", filtered.price_range.nunique() if len(filtered) else 0)

st.subheader("Filtered data")
st.dataframe(filtered.head(100), use_container_width=True)

chart = st.selectbox("Choose chart", ["Price range count", "Feature histogram", "Feature vs price range", "Correlation heatmap"])
if filtered.empty:
    st.warning("No rows match the filters.")
else:
    fig, ax = plt.subplots(figsize=(9, 5))
    if chart == "Price range count":
        filtered.price_range.value_counts().sort_index().plot(kind="bar", ax=ax)
        ax.set_xlabel("Price range")
        ax.set_ylabel("Number of mobiles")
    elif chart == "Feature histogram":
        chosen = st.selectbox("Feature", numeric, key="hist")
        ax.hist(filtered[chosen], bins=20)
        ax.set_xlabel(chosen)
    elif chart == "Feature vs price range":
        chosen = st.selectbox("Feature", numeric, key="scatter")
        ax.scatter(filtered[chosen], filtered.price_range, alpha=0.5)
        ax.set_xlabel(chosen)
        ax.set_ylabel("Price range")
    else:
        corr = filtered.select_dtypes("number").drop(columns=["id"], errors="ignore").corr()
        sns.heatmap(corr, cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Try a prediction")
with st.form("predict"):
    values = {}
    cols = st.columns(2)
    for i, f in enumerate(features):
        lo, hi, default = float(data[f].min()), float(data[f].max()), float(data[f].median())
        with cols[i % 2]:
            if data[f].nunique() <= 2:
                values[f] = st.selectbox(f, sorted(data[f].unique().tolist()))
            else:
                values[f] = st.number_input(f, min_value=lo, max_value=hi, value=default)
    submitted = st.form_submit_button("Predict")
if submitted:
    row = pd.DataFrame([values], columns=features)
    pred = int(model.predict(row)[0])
    st.success(f"Predicted price range: {pred}")
    st.bar_chart(pd.DataFrame({"Probability": model.predict_proba(row)[0]}, index=model.classes_))
