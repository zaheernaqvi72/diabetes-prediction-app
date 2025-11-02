import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import streamlit as st

@st.cache_data
def load_data(file_path="../data/pima-data.csv"):
    """Load and preprocess the PIMA diabetes dataset."""
    df = pd.read_csv(file_path)
    df["diabetes"] = df["diabetes"].map({True: 1, False: 0})
    return df

@st.cache_data
def preprocess_data(df):
    """Split, scale, and return train/test datasets."""
    features = ["num_preg", "glucose_conc", "diastolic_bp", "insulin",
                "bmi", "diab_pred", "age", "skin"]
    X = df[features]
    y = df["diabetes"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, features
