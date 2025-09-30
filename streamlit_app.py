import streamlit as st
import joblib
import numpy as np
import os
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, '..', 'models', 'final_model.pkl')
MODEL_PATH = os.path.normpath(MODEL_PATH)

try:
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at: {MODEL_PATH}")
        st.info("Please ensure the model file exists at this location.")
        model = None
    else:
        model = joblib.load(MODEL_PATH)
        st.success(f"Model loaded successfully!")
except Exception as e:
    st.error(f"An error occurred: {e}")
    model = None

st.set_page_config(page_title="Heart Disease Prediction", page_icon='💕')
st.title("Heart Disease Prediction")
st.write("""
    Please Enter the Patient's information to predict the probability of heart disease...
""")

st.header("Patient Health Parameters")

ca_0_0 = st.selectbox("Number of major vessels: 0 (1 if ca_0.0 selected)", options=[0, 1], index=0, help="Is 'ca' 0.0? (1 for yes, 0 for no).")
thalach = st.number_input("Maximum Heart Rate Achieved (thalach)", value=0.0, format="%.3f")
thal_3_0 = st.selectbox("Thal: Normal (1 if thal_3.0 selected)", options=[0, 1], index=0, help="Is thal 3.0? (1 for yes, 0 for no).")
oldpeak = st.number_input("ST depression induced by exercise (oldpeak)", value=0.0, format="%.3f")
age = st.number_input("Age", value=0.0, format="%.3f")
cp_4 = st.selectbox("Chest Pain Type: Asymptomatic (1 if cp_4 selected)", options=[0, 1], index=0)
thal_7_0 = st.selectbox("Thal: Reversible Defect (1 if thal_7.0 selected)", options=[0, 1], index=0)
trestbps = st.number_input("Resting Blood Pressure (trestbps)", value=0.0, format="%.3f")
chol = st.number_input("Serum Cholestoral in mg/dl (chol)", value=0.0, format="%.3f")
exang_1 = st.selectbox("Exercise Induced Angina: Yes (1)", options=[0, 1], index=0)
exang_0 = st.selectbox("Exercise Induced Angina: No (1 if exang_0 selected)", options=[0, 1], index=0)
slope_1 = st.selectbox("Slope: Upsloping (1 if slope_1 selected)", options=[0, 1], index=0)

features = [
    ca_0_0, thalach, thal_3_0, oldpeak, age, cp_4, thal_7_0,
    trestbps, chol, exang_1, exang_0, slope_1
]


if st.button("Predict Heart Disease"):
    if model is not None:
        try:
            # Convert features to numpy array and reshape for prediction
            input_data = np.array(features).reshape(1, -1)

            # Make prediction
            prediction = model.predict(input_data)
            prediction_proba = model.predict_proba(input_data)

            predicted_class = int(prediction[0])
            probability_no_disease = float(prediction_proba[0][0])
            probability_disease = float(prediction_proba[0][1])

            st.subheader("Prediction Result:")
            if predicted_class == 1:
                st.error(f"Prediction: Disease Present (Probability: {probability_disease:.2%})")
                st.write(f"Based on the input parameters, the model predicts a **{probability_disease:.2%}** chance of heart disease.")
            else:
                st.success(f"Prediction: No Disease (Probability: {probability_no_disease:.2%})")
                st.write(f"Based on the input parameters, the model predicts a **{probability_no_disease:.2%}** chance of no heart disease.")

            st.info("Note: These predictions are based on the trained machine learning model and should not be used as medical advice.")

        except ValueError as e:
            st.error(f"Input Error: {e}. Please ensure all fields are filled correctly.")
        except Exception as e:
            st.error(f"An unexpected error occurred during prediction: {e}")
    else:
        st.warning("Model not loaded. Cannot make predictions.")