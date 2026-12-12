import pandas as pd
import streamlit as st
from model.predict import inference

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
st.title("Customer Churn Prediction")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("gender", ["Female", "Male"])
    SeniorCitizen = st.selectbox("SeniorCitizen", [0, 1])
    Partner = st.selectbox("Partner", ["Yes", "No"])
    Dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.number_input("tenure (months)", min_value=0, max_value=100, value=12)
    PhoneService = st.selectbox("PhoneService", ["Yes", "No"])
    MultipleLines = st.selectbox(
        "MultipleLines", ["No", "Yes", "No phone service"]
    )

with col2:
    InternetService = st.selectbox(
        "InternetService", ["DSL", "Fiber optic", "No"]
    )
    OnlineSecurity = st.selectbox(
        "OnlineSecurity", ["No", "Yes", "No internet service"]
    )
    OnlineBackup = st.selectbox(
        "OnlineBackup", ["No", "Yes", "No internet service"]
    )
    DeviceProtection = st.selectbox(
        "DeviceProtection", ["No", "Yes", "No internet service"]
    )
    TechSupport = st.selectbox(
        "TechSupport", ["No", "Yes", "No internet service"]
    )
    StreamingTV = st.selectbox(
        "StreamingTV", ["No", "Yes", "No internet service"]
    )
    StreamingMovies = st.selectbox(
        "StreamingMovies", ["No", "Yes", "No internet service"]
    )

with col3:
    Contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    PaperlessBilling = st.selectbox("PaperlessBilling", ["Yes", "No"])
    PaymentMethod = st.selectbox(
        "PaymentMethod",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    MonthlyCharges = st.number_input(
        "MonthlyCharges", min_value=0.0, value=70.0, step=0.5
    )
    TotalCharges = st.number_input(
        "TotalCharges", min_value=0.0, value=840.0, step=1.0
    )

if st.button("Predict Churn"):
    input_df = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": SeniorCitizen,
                "Partner": Partner,
                "Dependents": Dependents,
                "tenure": tenure,
                "PhoneService": PhoneService,
                "MultipleLines": MultipleLines,
                "InternetService": InternetService,
                "OnlineSecurity": OnlineSecurity,
                "OnlineBackup": OnlineBackup,
                "DeviceProtection": DeviceProtection,
                "TechSupport": TechSupport,
                "StreamingTV": StreamingTV,
                "StreamingMovies": StreamingMovies,
                "Contract": Contract,
                "PaperlessBilling": PaperlessBilling,
                "PaymentMethod": PaymentMethod,
                "MonthlyCharges": MonthlyCharges,
                "TotalCharges": TotalCharges,
            }
        ]
    )

    pred, prob = inference(input_df)

    if pred == 1:
        st.error(f"Prediction: Churn = Yes (Probability: {prob:.2%})")
    else:
        st.success(f"Prediction: Churn = No (Churn Probability: {prob:.2%})")