import streamlit as st
import numpy as np
import pandas as pd
import time
from utils.data_utils import load_data, preprocess_data
from utils.model_utils import train_default_model, tune_hyperparameters, save_model
from utils.eval_utils import (
    evaluate_model, plot_confusion_matrix, plot_roc_curve,
    plot_feature_importance, plot_gridsearch_heatmap
)
from utils.ui_utils import get_user_input

# ----------------------------- CONFIG -----------------------------
st.set_page_config(page_title="Diabetes Prediction App", layout="wide")
st.title("Diabetes Prediction App")
st.write("Predict the likelihood of diabetes using a Random Forest Classifier with hyperparameter tuning.")

# ----------------------------- MAIN APP -----------------------------
def main():
    df = load_data()
    X_train, X_test, y_train, y_test, scaler, features = preprocess_data(df)

    st.sidebar.header("Model Options")
    tune = st.sidebar.checkbox("Enable Hyperparameter Tuning")

    # Model training
    if tune:
        st.subheader("Running Hyperparameter Tuning...")
        grid, model = tune_hyperparameters(X_train, y_train)
        st.success(f"Best Parameters: {grid.best_params_}")
        results_df = pd.DataFrame(grid.cv_results_)
        st.pyplot(plot_gridsearch_heatmap(results_df))
    else:
        model = train_default_model(X_train, y_train)

    save_model(model, scaler)

    # User input
    st.subheader("Enter Patient Details")
    input_data = get_user_input()

    if st.button("Predict"):
        with st.spinner("Analyzing..."):
            time.sleep(1)
            scaled_input = scaler.transform(input_data)
            proba = model.predict_proba(scaled_input)[0]
            prediction = np.argmax(proba)
            confidence = proba[prediction] * 100

        result = "Diabetic" if prediction == 1 else "Non-Diabetic"
        if prediction == 1:
            st.error(f"Prediction: {result} ({confidence:.2f}% confidence)")
        else:
            st.success(f"Prediction: {result} ({confidence:.2f}% confidence)")

    # Evaluation
    st.subheader("Model Evaluation")
    default_model = train_default_model(X_train, y_train)
    default_metrics, y_pred_default = evaluate_model(default_model, X_test, y_test)
    tuned_metrics, y_pred_tuned = evaluate_model(model, X_test, y_test)

    metrics_df = pd.DataFrame([default_metrics, tuned_metrics], index=["Default", "Current Model"])
    st.dataframe(metrics_df)

    st.pyplot(plot_confusion_matrix(y_test, y_pred_tuned))
    st.pyplot(plot_roc_curve({"Default": default_model, "Current": model}, X_test, y_test))

    st.subheader("Feature Importance")
    feat_df = plot_feature_importance(model, features)
    st.bar_chart(feat_df.set_index("Feature"))

if __name__ == "__main__":
    main()
