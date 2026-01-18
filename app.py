import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.title("🩺 Diabetes Risk Predictor - Honors ML Project")
st.markdown("Enter metrics for Random Forest prediction (Pima Dataset, 77% acc.)")

@st.cache_resource
def load_models():
    model = joblib.load('model.joblib')
    scaler = joblib.load('scaler.joblib')
    return model, scaler

model, scaler = load_models()

cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
input_data = [st.number_input(c, 0.0, 100.0, 30.0) for c in cols]

if st.button("🔮 Predict", type="primary"):
    data = np.array([input_data])
    data_scaled = scaler.transform(data)
    pred = model.predict(data_scaled)[0]
    prob = model.predict_proba(data_scaled)[0][1]
    st.balloons()
    st.metric("Risk Probability", f"{prob:.1%}")
    st.success("✅ Low Risk" if pred == 0 else "⚠️ High Risk")
