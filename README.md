# Diabetes Prediction App

A **Streamlit-based interactive web application** that predicts the likelihood of diabetes using the **Random Forest Classifier**.

This project demonstrates **machine learning model development, hyperparameter tuning, performance visualization**, and **real-time user prediction** in an easy-to-use dashboard.

---

## Features

- Load and preprocess the **PIMA Diabetes dataset**
- **Train/Test split and scaling** using `StandardScaler`
- **Random Forest Classifier** with optional **GridSearchCV hyperparameter tuning**
- Interactive **data visualization and performance metrics**
- Real-time **patient data input and diabetes prediction**
- **ROC Curve**, **Confusion Matrix**, and **Feature Importance** plots
- **Model persistence** with pickle

---

## Tech Stack

| Category          | Technologies Used                 |
| ----------------- | --------------------------------- |
| **Frontend**      | [Streamlit](https://streamlit.io) |
| **Backend / ML**  | Python, Scikit-learn              |
| **Data Handling** | Pandas, NumPy                     |
| **Visualization** | Matplotlib, Seaborn               |
| **Model Storage** | Pickle                            |

---

## Project Structure

```
📁 diabetes-prediction-app/
│
├── app.py                        # Main Streamlit application
│
├── data
│   └── pima-data.csv             # PIMA Diabetes dataset
│
├── diabetes_model.pkl            # Saved trained model and scaler
│
├── utils/
│   ├── data_utils.py             # Data loading and preprocessing
│   ├── model_utils.py            # Model training and tuning
│   ├── eval_utils.py             # Evaluation and visualization
│   └── ui_utils.py               # Streamlit input and layout functions
│
├── requirements.txt              # Dependencies
└── README.md                     # Project documentation

```
---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/zaheernaqvi72/diabetes-prediction-app.git
cd diabetes-prediction-app
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate     # for macOS/Linux
venv\Scripts\activate        # for Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Run the App

Run the Streamlit server:

```bash
streamlit run app.py
```

Once running, open the provided **local URL** (typically `http://localhost:8501`) in your browser.

---

## Usage Guide

1. **Upload or use default dataset** (`pima-data.csv`)
2. Choose whether to **Enable Hyperparameter Tuning** from the sidebar
3. Input patient details (e.g., glucose level, BMI, insulin, etc.)
4. Click **Predict** to get results
5. View **Model Evaluation** and **Visualizations**:

   * Confusion Matrix
   * ROC Curve
   * Feature Importance Chart

---

## Model Overview

* **Algorithm:** Random Forest Classifier
* **Metrics:** Accuracy, Precision, Recall, F1-Score
* **Hyperparameter Tuning:** GridSearchCV
* **Features:**

  * Number of Pregnancies
  * Glucose Concentration
  * Diastolic Blood Pressure
  * Insulin Level
  * BMI
  * Diabetes Pedigree Function
  * Age
  * Skin Thickness

---

## Modularization

| Module               | Description                                         |
| -------------------- | --------------------------------------------------- |
| **`data_utils.py`**  | Handles dataset loading and preprocessing           |
| **`model_utils.py`** | Defines training and hyperparameter tuning          |
| **`eval_utils.py`**  | Contains evaluation metrics and visualizations      |
| **`ui_utils.py`**    | Manages Streamlit components (input forms, layouts) |


---

## Example Visuals

* ✅ **Accuracy, Precision, Recall, F1 Score Table**
* ✅ **Confusion Matrix Heatmap**
* ✅ **ROC Curve for Model Comparison**
* ✅ **Feature Importance Bar Chart**

---

## Model Persistence

A trained model and scaler are saved automatically after training:

```python
with open("diabetes_model.pkl", "wb") as f:
    pickle.dump((model, scaler), f)
```

You can later load it using:

```python
model, scaler = pickle.load(open("diabetes_model.pkl", "rb"))
```

---

## Author

**Sayed Zaheer Abass**
M.Sc. Artificial Intelligence & Machine Learning,
Jamia Millia Islamia (JMI)
[LinkedIn](https://linkedin.com/in/sayed-zaheer-abass) | [GitHub](https://github.com/zaheernaqvi72)

---

## License

This project is licensed under the **MIT License**.
You are free to use, modify, and distribute it with attribution.
