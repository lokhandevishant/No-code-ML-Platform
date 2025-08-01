# No-Code Machine Learning Platform

## Project Overview
This is a web-based, no-code machine learning platform built using Streamlit, enabling users to upload datasets, preprocess data, select and train machine learning models, evaluate their performance, and download trained models. The application supports both regression and classification tasks with a variety of algorithms and hyperparameter tuning options.

## Features
- **Data Upload**: Supports CSV, Excel, and SQLite database files.
- **Data Exploration**: Displays data preview, summary statistics, and missing value information.
- **Data Preparation**: Allows target and feature selection, and train-test split ratio adjustment.
- **Model Selection**: Offers a range of regression and classification algorithms.
- **Hyperparameter Tuning**: Dynamic input widgets for tuning model parameters.
- **Model Evaluation**: Displays relevant metrics and visualizations (e.g., actual vs. predicted, confusion matrix).
- **Model Download**: Saves trained models in `.joblib` format.

## Requirements
- Python 3.8+
- Libraries listed in `requirements.txt`

## How to Run Locally
1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd <repository-folder>
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
4. Open your browser and navigate to `http://localhost:8501`.

## How to Deploy on Streamlit Cloud
1. Push your code to a GitHub repository.
2. Sign up/log in to [Streamlit Cloud](https://streamlit.io/cloud).
3. Create a new app and connect it to your GitHub repository.
4. Specify `app.py` as the main file.
5. Deploy the app and access it via the provided URL.

## Screenshots
*(Add screenshots or GIFs here to demonstrate key features, e.g., data upload, model training, visualizations)*

## Project Structure
- `app.py`: Main Streamlit application.
- `data_handling.py`: Functions for data loading and preprocessing.
- `model_training.py`: Functions for model training and evaluation.
- `visualizations.py`: Functions for creating visualizations.
- `requirements.txt`: List of required Python libraries.
- `README.md`: Project documentation.

## Notes
- Ensure your dataset is clean and compatible with the supported formats.
- For SQLite databases, select the appropriate table after upload.
- The application handles basic preprocessing (e.g., encoding, imputation, scaling) automatically.