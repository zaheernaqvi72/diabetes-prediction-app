import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc
)

def evaluate_model(model, X_test, y_test):
    """Compute evaluation metrics."""
    y_pred = model.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1 Score": f1_score(y_test, y_pred),
    }
    return metrics, y_pred

def plot_confusion_matrix(y_test, y_pred):
    """Generate confusion matrix heatmap."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Non-Diabetic", "Diabetic"],
                yticklabels=["Non-Diabetic", "Diabetic"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return fig

def plot_roc_curve(models, X_test, y_test):
    """Plot ROC curve comparison."""
    fig, ax = plt.subplots()
    for label, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc:.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend()
    return fig

def plot_feature_importance(model, features):
    """Return feature importance as dataframe."""
    importances = model.feature_importances_
    feat_df = pd.DataFrame({"Feature": features, "Importance": importances}) \
                .sort_values(by="Importance", ascending=False)
    return feat_df

def plot_gridsearch_heatmap(results_df):
    """Plot GridSearchCV accuracy heatmap."""
    pivot_table = results_df.pivot_table(
        values="mean_test_score",
        index="param_max_depth",
        columns="param_n_estimators"
    )
    fig, ax = plt.subplots()
    sns.heatmap(pivot_table, annot=True, cmap="Blues", fmt=".3f")
    ax.set_title("GridSearchCV Accuracy Heatmap (max_depth vs n_estimators)")
    return fig
