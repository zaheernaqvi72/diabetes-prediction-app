import numpy as np
import streamlit as st

def get_user_input():
    """Collect patient data from Streamlit UI."""
    col1, col2, col3, col4 = st.columns(4)
    num_preg = col1.number_input("Number of Pregnancies", 0, 20, 1)
    glucose_conc = col2.number_input("Glucose Concentration", 0, 200, 100)
    diastolic_bp = col3.number_input("Diastolic Blood Pressure", 0, 150, 70)
    insulin = col4.number_input("Insulin Level", 0, 500, 10)
    bmi = col1.number_input("BMI", 0.0, 70.0, 25.0)
    diab_pred = col2.number_input("Diabetes Pedigree Function", 0.0, 2.5, 0.5)
    age = col3.number_input("Age", 1, 120, 30)
    skin = col4.number_input("Skin Thickness", 0.0, 2.0, 1.0)
    return np.array([[num_preg, glucose_conc, diastolic_bp, insulin, bmi, diab_pred, age, skin]])
