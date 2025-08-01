import streamlit as st
import pandas as pd
import sqlite3
import os
from data_handling import load_data, get_data_summary, get_missing_values
from model_training import train_model, evaluate_model
from visualizations import plot_actual_vs_predicted, plot_residuals, plot_confusion_matrix, plot_roc_curve, plot_feature_importance
import joblib

# Streamlit page configuration
st.set_page_config(page_title="No-Code ML Platform", layout="wide")

def main():
    st.title("No-Code Machine Learning Platform")
    st.markdown("Build, train, and evaluate machine learning models without coding!")

    # File upload
    st.header("1. Data Upload")
    uploaded_file = st.file_uploader("Upload your dataset", type=["csv", "xlsx", "db"])
    data = None
    table_name = None
    if uploaded_file:
        try:
            file_extension = os.path.splitext(uploaded_file.name)[1].lower()
            if file_extension == ".db":
                conn = sqlite3.connect(uploaded_file)
                tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)
                table_name = st.selectbox("Select table from database", tables['name'])
                data = load_data(uploaded_file, file_extension, table_name)
                conn.close()
            else:
                data = load_data(uploaded_file, file_extension)
            st.success("Data loaded successfully!")
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")

    if data is not None:
        # Data preview and summary
        st.header("2. Data Exploration")
        st.subheader("Data Preview")
        st.write(data.head())
        st.subheader("Data Summary")
        st.write(get_data_summary(data))
        st.subheader("Missing Values")
        missing_info = get_missing_values(data)
        st.write(missing_info)

        # Feature and target selection
        st.header("3. Data Preparation")
        columns = data.columns.tolist()
        target = st.selectbox("Select target variable", columns)
        features = st.multiselect("Select features", [col for col in columns if col != target])
        train_size = st.slider("Training data split ratio", 0.7, 0.9, 0.8, 0.05)

        # Model selection
        st.header("4. Model Selection")
        task_type = st.radio("Select task type", ["Regression", "Classification"])
        model_options = {
            "Regression": [
                "Linear Regression", "Ridge Regression", "Lasso Regression",
                "K-Nearest Neighbors Regressor", "Decision Tree Regressor",
                "Random Forest Regressor", "Gradient Boosting Regressor", "SVR"
            ],
            "Classification": [
                "Logistic Regression", "K-Nearest Neighbors Classifier",
                "Decision Tree Classifier", "Random Forest Classifier",
                "Gradient Boosting Classifier", "SVM Classifier", "Naive Bayes"
            ]
        }
        selected_model = st.selectbox("Select model", model_options[task_type])

        # Hyperparameter tuning
        st.header("5. Hyperparameter Tuning")
        params = {}
        if selected_model in ["K-Nearest Neighbors Regressor", "K-Nearest Neighbors Classifier"]:
            params['n_neighbors'] = st.slider("Number of neighbors", 1, 15, 5)
        elif selected_model in ["Decision Tree Regressor", "Decision Tree Classifier"]:
            params['max_depth'] = st.slider("Max depth", 1, 20, 5)
            params['min_samples_split'] = st.slider("Min samples split", 2, 10, 2)
            params['min_samples_leaf'] = st.slider("Min samples leaf", 1, 10, 1)
        elif selected_model in ["Random Forest Regressor", "Random Forest Classifier"]:
            params['n_estimators'] = st.slider("Number of trees", 10, 200, 100)
            params['max_depth'] = st.slider("Max depth", 1, 20, 5)
        elif selected_model in ["Gradient Boosting Regressor", "Gradient Boosting Classifier"]:
            params['n_estimators'] = st.slider("Number of trees", 10, 200, 100)
            params['max_depth'] = st.slider("Max depth", 1, 20, 3)
            params['learning_rate'] = st.slider("Learning rate", 0.01, 0.3, 0.1, 0.01)
        elif selected_model in ["SVR", "SVM Classifier"]:
            params['C'] = st.slider("C parameter", 0.1, 10.0, 1.0, 0.1)
            params['kernel'] = st.selectbox("Kernel", ["linear", "rbf", "poly"])
            if params['kernel'] == "rbf":
                params['gamma'] = st.slider("Gamma", 0.001, 1.0, 0.1, 0.001)

        # Model training
        st.header("6. Model Training & Evaluation")
        if st.button("Train Model") and features and target:
            try:
                with st.spinner("Training model..."):
                    model, X_test, y_test = train_model(data, features, target, selected_model, params, train_size)
                    metrics, is_classification = evaluate_model(model, X_test, y_test, task_type)
                st.success("Model trained successfully!")
                
                # Display metrics
                st.subheader("Evaluation Metrics")
                for metric, value in metrics.items():
                    st.write(f"{metric}: {value:.4f}" if isinstance(value, float) else f"{metric}:\n{value}")

                # Visualizations
                st.subheader("Visualizations")
                if task_type == "Regression":
                    fig = plot_actual_vs_predicted(model, X_test, y_test)
                    st.plotly_chart(fig)
                    fig = plot_residuals(model, X_test, y_test)
                    st.plotly_chart(fig)
                else:
                    fig = plot_confusion_matrix(metrics.get("Confusion Matrix"))
                    st.plotly_chart(fig)
                    fig = plot_roc_curve(model, X_test, y_test)
                    st.plotly_chart(fig)
                
                if selected_model in ["Decision Tree Regressor", "Decision Tree Classifier", 
                                   "Random Forest Regressor", "Random Forest Classifier",
                                   "Gradient Boosting Regressor", "Gradient Boosting Classifier"]:
                    fig = plot_feature_importance(model, features)
                    st.plotly_chart(fig)

                # Model download
                st.header("7. Model Download")
                model_filename = f"{selected_model.lower().replace(' ', '_')}_model.joblib"
                joblib.dump(model, model_filename)
                with open(model_filename, 'rb') as f:
                    st.download_button(
                        label="Download Model",
                        data=f,
                        file_name=model_filename,
                        mime="application/octet-stream"
                    )
            except Exception as e:
                st.error(f"Error during training: {str(e)}")

if __name__ == "__main__":
    main()