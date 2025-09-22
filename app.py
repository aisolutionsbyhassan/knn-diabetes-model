import streamlit as st
import numpy as np
import joblib

# Load the trained model (KNN or whatever you saved)
model = joblib.load("diabetes.pkl")

# ---- Page Config ----
st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")

# ---- Hide Streamlit Footer and Menu ----
hide_streamlit_style = """
<style>
#MainMenu {visibility: hidden;}   /* hides top-right menu */
footer {visibility: hidden;}      /* hides bottom footer with PP/GitHub link */
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# ---- App Title ----
st.title("🩺 Diabetes Prediction App")
st.markdown(
    """
    Enter the patient details below.  
    *(Model trained on 5 features)*  
    """
)

# ---- User Inputs ----
pregnancies = st.number_input("Pregnancies", min_value=0, step=1)
glucose = st.number_input("Glucose Level (mg/dL)", min_value=0.0)
bmi = st.number_input("BMI", min_value=0.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, format="%.3f")
age = st.number_input("Age", min_value=0, step=1)

# ---- Prediction ----
if st.button("Predict"):
    features = np.array([[pregnancies, glucose, bmi, dpf, age]])
    prediction = model.predict(features)[0]

    st.subheader("Prediction Result")
    if prediction == 1:
        st.error("🚨 The patient is **likely diabetic**.")
    else:
        st.success("✅ The patient is **not likely diabetic**.")


