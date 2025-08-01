from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import numpy as np
from data_handling import preprocess_data

def train_model(data, features, target, model_name, params, train_size):
    """Train the selected machine learning model."""
    X, y, preprocessor = preprocess_data(data, features, target)
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=train_size, random_state=42)
    
    model_dict = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(**params),
        "Lasso Regression": Lasso(**params),
        "K-Nearest Neighbors Regressor": KNeighborsRegressor(**params),
        "Decision Tree Regressor": DecisionTreeRegressor(**params),
        "Random Forest Regressor": RandomForestRegressor(**params),
        "Gradient Boosting Regressor": GradientBoostingRegressor(**params),
        "SVR": SVR(**params),
        "Logistic Regression": LogisticRegression(**params),
        "K-Nearest Neighbors Classifier": KNeighborsClassifier(**params),
        "Decision Tree Classifier": DecisionTreeClassifier(**params),
        "Random Forest Classifier": RandomForestClassifier(**params),
        "Gradient Boosting Classifier": GradientBoostingClassifier(**params),
        "SVM Classifier": SVC(**params),
        "Naive Bayes": GaussianNB()
    }
    
    model = model_dict[model_name]
    model.fit(X_train, y_train)
    return model, X_test, y_test

def evaluate_model(model, X_test, y_test, task_type):
    """Evaluate the trained model."""
    metrics = {}
    is_classification = task_type == "Classification"
    
    if is_classification:
        y_pred = model.predict(X_test)
        metrics["Accuracy"] = accuracy_score(y_test, y_pred)
        metrics["Precision"] = precision_score(y_test, y_pred, average='weighted')
        metrics["Recall"] = recall_score(y_test, y_pred, average='weighted')
        metrics["F1-Score"] = f1_score(y_test, y_pred, average='weighted')
        metrics["Confusion Matrix"] = confusion_matrix(y_test, y_pred)
        if hasattr(model, "predict_proba"):
            metrics["ROC AUC"] = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1], multi_class='ovr')
    else:
        y_pred = model.predict(X_test)
        metrics["MAE"] = mean_absolute_error(y_test, y_pred)
        metrics["MSE"] = mean_squared_error(y_test, y_pred)
        metrics["RMSE"] = np.sqrt(metrics["MSE"])
        metrics["R-squared"] = r2_score(y_test, y_pred)
    
    return metrics, is_classification