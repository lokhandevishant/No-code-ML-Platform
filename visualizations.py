import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_actual_vs_predicted(model, X_test, y_test):
    """Create actual vs predicted plot for regression."""
    y_pred = model.predict(X_test)
    fig = px.scatter(x=y_test, y=y_pred, labels={'x': 'Actual', 'y': 'Predicted'},
                     title="Actual vs Predicted Values")
    fig.add_trace(go.Scatter(x=[y_test.min(), y_test.max()], y=[y_test.min(), y_test.max()],
                            mode='lines', name='Ideal', line=dict(color='red', dash='dash')))
    return fig

def plot_residuals(model, X_test, y_test):
    """Create residuals plot for regression."""
    y_pred = model.predict(X_test)
    residuals = y_test - y_pred
    fig = px.scatter(x=y_pred, y=residuals, labels={'x': 'Predicted', 'y': 'Residuals'},
                     title="Residuals Plot")
    fig.add_hline(y=0, line_dash="dash", line_color="red")
    return fig

def plot_confusion_matrix(cm):
    """Create confusion matrix heatmap."""
    fig = px.imshow(cm, text_auto=True, labels=dict(x="Predicted", y="Actual"),
                    title="Confusion Matrix")
    return fig

def plot_roc_curve(model, X_test, y_test):
    """Create ROC curve for classification."""
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name='ROC Curve'))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random',
                               line=dict(dash='dash')))
        fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate",
                         yaxis_title="True Positive Rate")
        return fig
    return None

def plot_feature_importance(model, features):
    """Create feature importance plot for tree-based models."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        fig = px.bar(x=importances, y=features, orientation='h',
                     labels={'x': 'Importance', 'y': 'Features'},
                     title="Feature Importance")
        return fig
    return None