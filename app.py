import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

# Load Model and Preprocessors
model = tf.keras.models.load_model('model.h5')

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('encoders.pkl', 'rb') as f:
    label_encoders = pickle.load(f)

# Streamlit UI
st.set_page_config(page_title="Smart Loan Approval Predictor", page_icon="🏦")
st.title("🏦 Smart Loan Approval Predictor")
st.write("Predict whether a loan application will be **Approved** or **Rejected** using AI.")

# Collect User Input
gender = st.selectbox("Gender", label_encoders['Gender'].classes_)
married = st.selectbox("Married", label_encoders['Married'].classes_)
education = st.selectbox("Education", label_encoders['Education'].classes_)
income = st.number_input("Applicant Income ($)", min_value=0)
loan_amount = st.number_input("Loan Amount ($)", min_value=0)
credit_history = st.selectbox("Credit History (1=Good, 0=Bad)", [1, 0])

# Prepare Input Data
input_data = pd.DataFrame([{
    "Gender": label_encoders['Gender'].transform([gender])[0],
    "Married": label_encoders['Married'].transform([married])[0],
    "Education": label_encoders['Education'].transform([education])[0],
    "ApplicantIncome": income,
    "LoanAmount": loan_amount,
    "Credit_History": credit_history
}])

# Scale features
input_scaled = scaler.transform(input_data)

# Prediction
prediction_proba = model.predict(input_scaled)[0][0]
prediction = 1 if prediction_proba > 0.5 else 0

# Show Result
st.subheader("Prediction Result")
st.write(f"**Approval Probability:** {prediction_proba:.2f}")

if prediction == 1:
    st.success("✅ Loan Likely Approved!")
else:
    st.error("❌ Loan Likely Rejected!")

# Extra: Info
st.markdown("""
---
**Note:** This is a demo AI model.  
Accuracy depends on the quality and size of the training dataset.
""")
