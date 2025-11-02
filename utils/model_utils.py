import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

def train_default_model(X_train, y_train):
    """Train default Random Forest model."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

def tune_hyperparameters(X_train, y_train):
    """Perform hyperparameter tuning using GridSearchCV."""
    param_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [3, 5, 7, None],
        "min_samples_split": [2, 5, 10],
    }

    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
        return_train_score=True,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    return grid, best_model

def save_model(model, scaler, filename="diabetes_model.pkl"):
    """Save model and scaler."""
    with open(filename, "wb") as f:
        pickle.dump((model, scaler), f)

def load_model(filename="diabetes_model.pkl"):
    """Load saved model and scaler."""
    with open(filename, "rb") as f:
        return pickle.load(f)
