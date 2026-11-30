import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Custom Dataset Analysis", page_icon="📊", layout="wide")
st.title("Mobile Price Analysis — Custom Dataset")
st.write("Upload a CSV, choose its target column, and view basic insights and a model result.")

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

@st.cache_data
def read_csv(file_bytes):
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))

def preprocess(df, target):
    
    df = df.dropna(subset=[target]).copy()
    X = df.drop(columns=[target]).select_dtypes(include="number").copy()
    y = df[target]
    if X.empty:
        raise ValueError("No numeric feature columns were found.")
    X = X.fillna(X.median())
    return X, y

if uploaded:
    try:
        data = read_csv(uploaded.getvalue())
        st.subheader("Dataset preview")
        st.dataframe(data.head(10), use_container_width=True)
        st.write(f"Rows: **{len(data)}** | Columns: **{len(data.columns)}**")

        target = st.selectbox("Select the column to predict (target)", data.columns)
        if st.button("Analyze dataset"):
            X, y = preprocess(data, target)
            if y.nunique() < 2:
                st.error("The target must contain at least two different classes.")
            else:
                st.subheader("Key insights")
                c1, c2, c3 = st.columns(3)
                c1.metric("Rows used", len(X))
                c2.metric("Numeric features", X.shape[1])
                c3.metric("Target classes", y.nunique())
                st.write("Missing values by column:")
                st.dataframe(data.isna().sum().rename("Missing values").to_frame())

              
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
                model = RandomForestClassifier(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)
                st.metric("Test accuracy", f"{accuracy_score(y_test, predictions):.3f}")
                st.write("Feature importance:")
                importance = pd.DataFrame({
                    "Feature": X.columns,
                    "Importance": model.feature_importances_
                }).sort_values("Importance", ascending=False)
                st.dataframe(importance, hide_index=True, use_container_width=True)
    except Exception as e:
        st.error(f"Could not process this file: {e}")
else:
    st.info("Upload a CSV to begin. For the project dataset, use train.csv.")
