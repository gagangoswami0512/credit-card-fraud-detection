import joblib
import streamlit as st
import pandas as pd

# Load model and scaler
model = joblib.load(open("rf_smote_model.pkl", "rb"))
scaler = joblib.load(open("scaler.pkl", "rb"))

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("Credit Card Fraud Detection")
st.write(
    "Predicts whether a transaction is fraudulent or not"
)

uploaded_file = st.file_uploader(
    "Upload CSV File Here:",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")
        st.dataframe(df.head())

        expected_columns = [
            "Time",
            "V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
            "V11","V12","V13","V14","V15","V16","V17","V18","V19",
            "V20","V21","V22","V23","V24","V25","V26","V27","V28",
            "Amount"
        ]

        if list(df.columns) != expected_columns:
            st.error(
                "CSV columns must be: Time, V1-V28, Amount"
            )

        else:

            if st.button("Predict"):

                scaled_data = scaler.transform(df)

                predictions = model.predict(scaled_data)

                probabilities = model.predict_proba(scaled_data)

                result_df = pd.DataFrame({"Prediction": predictions, "Probability of Fraud": (probabilities[:, 1]*100).round(2)})
                st.dataframe(result_df)

                csv = result_df.to_csv(index=False)

                st.download_button(
                    "Download Results",
                    csv,
                    "predictions.csv",
                    "text/csv"
                )

    except Exception as e:
        st.error(f"Error: {e}")

    result = df.copy()
    predictions = model.predict(scaler.transform(df))
    result["Prediction"] = predictions
    fraud_count = result["Prediction"].sum()
    st.write("Fraudulent Transactions:", fraud_count)
    st.write("Legitimate Transactions:", len(df) - fraud_count)
    st.write("Total Transactions:", len(df))