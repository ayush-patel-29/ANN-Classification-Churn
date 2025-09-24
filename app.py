import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle

model = load_model('churn_model.h5')

# Load the encoders and scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
    
with open('label_encoder_geography.pkl', 'rb') as f:
    le_geography = pickle.load(f)

with open('label_encoder_gender.pkl', 'rb') as f:
    le_gender = pickle.load(f)

st.title("Customer Churn Prediction")

geography = st.selectbox("Geography", le_geography.classes_)
gender = st.selectbox("Gender", le_gender.classes_)
age = st.number_input("Age", min_value=18, max_value=100, value=30)
balance = st.number_input("Balance", min_value=0.0, value=1000.0)
credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)
tenure = st.number_input("Tenure", min_value=0, max_value=10, value=3)
num_of_products = st.number_input("Number of Products", min_value=1, max_value=4, value=1)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])


input_data = {
    'CreditScore': credit_score,
    'Geography': le_geography.transform([geography])[0],
    'Gender': le_gender.transform([gender])[0],
    'Age': age,
    'Tenure': tenure,
    'Balance': balance,
    'NumOfProducts': num_of_products,
    'HasCrCard': has_cr_card,
    'IsActiveMember': is_active_member,
    'EstimatedSalary': estimated_salary
}

if st.button("Predict Churn"):
    input_df = pd.DataFrame([input_data])
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)
    churn_prob = prediction[0][0]
    
    if churn_prob > 0.5:
        st.error(f"The customer is likely to churn with a probability of {churn_prob:.2f}")
    else:
        st.success(f"The customer is unlikely to churn with a probability of {churn_prob:.2f}")