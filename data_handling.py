import pandas as pd
import sqlite3
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import streamlit as st

def load_data(file, extension, table_name=None):
    """Load data from various file formats."""
    try:
        if extension == ".csv":
            return pd.read_csv(file)
        elif extension == ".xlsx":
            return pd.read_excel(file)
        elif extension == ".db":
            conn = sqlite3.connect(file)
            data = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
            conn.close()
            return data
    except Exception as e:
        raise Exception(f"Failed to load data: {str(e)}")

def get_data_summary(data):
    """Generate summary statistics for the dataset."""
    summary = pd.DataFrame({
        'Data Type': data.dtypes,
        'Unique Values': data.nunique(),
        'Missing Values': data.isnull().sum(),
        'Missing %': (data.isnull().sum() / len(data) * 100).round(2)
    })
    numerical_summary = data.describe().transpose()
    return summary.join(numerical_summary, how='left').fillna('-')

def get_missing_values(data):
    """Return information about missing values."""
    missing = data.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        'Missing Values': missing,
        'Percentage': (missing / len(data) * 100).round(2)
    })

def preprocess_data(data, features, target):
    """Handle preprocessing steps like encoding and imputation."""
    X = data[features]
    y = data[target]
    
    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
    
    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='mean'), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse=False), categorical_cols)
        ])
    
    X_processed = preprocessor.fit_transform(X)
    
    # Scale numerical features
    scaler = StandardScaler()
    if numerical_cols.size > 0:
        X_processed = scaler.fit_transform(X_processed)
    
    return X_processed, y, preprocessor