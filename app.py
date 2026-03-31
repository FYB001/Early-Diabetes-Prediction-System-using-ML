import streamlit as st
import numpy as np
import joblib
import pandas as pd

# Load model
model = joblib.load("model.pkl")

# Page config
st.set_page_config(page_title="Diabetes Prediction", layout="wide")

# Title
st.title("🩺 Early Diabetes Prediction System")
st.markdown("Enter patient details below to predict diabetes risk.")

# Form (clean UX)
with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Patient Information")

        pregnancies = st.number_input("Pregnancies", 0, 20, 1)
        glucose = st.number_input("Glucose", 0, 200, 120)
        blood_pressure = st.number_input("Blood Pressure", 0, 150, 70)
        skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)

    with col2:
        st.subheader("Health Indicators")

        insulin = st.number_input("Insulin", 0, 900, 80)
        bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
        age = st.number_input("Age", 0, 120, 30)

    submit = st.form_submit_button("🔍 Predict")

# Prediction
if submit:

    input_data = np.array([[pregnancies, glucose, blood_pressure,
                            skin_thickness, insulin, bmi, dpf, age]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.markdown("## 📊 Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ High Risk of Diabetes ({probability*100:.2f}%)")
    else:
        st.success(f"✅ Low Risk of Diabetes ({probability*100:.2f}%)")

    # Progress bar
    st.subheader("Risk Level")
    st.progress(int(probability * 100))

    # Chart
    st.subheader("Prediction Probability")

    prob_df = pd.DataFrame({
        "Outcome": ["No Diabetes", "Diabetes"],
        "Probability": [1 - probability, probability]
    })

    st.bar_chart(prob_df.set_index("Outcome"))