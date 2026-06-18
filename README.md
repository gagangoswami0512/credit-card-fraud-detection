Credit Card Fraud Detection

Overview

A Machine Learning project that detects fraudulent credit card transactions using a Random Forest Classifier trained on an imbalanced dataset. SMOTE was used to handle class imbalance and improve fraud detection performance. The project includes a Streamlit web application for uploading transaction data and generating predictions.

Features

- Fraud Detection using Random Forest
- Class Imbalance Handling with SMOTE
- Transaction Prediction from CSV Upload
- Fraud Probability Score
- Interactive Streamlit Interface
- Download Prediction Results

Tech Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- Imbalanced-Learn (SMOTE)
- Joblib
- Streamlit

Dataset

This project uses the Credit Card Fraud Detection dataset from Kaggle.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains anonymized transaction features ("V1-V28") obtained through PCA transformation along with "Time", "Amount", and the target variable "Class".

Model Performance

Metric| Score
Accuracy| 99.94%
Precision| 84.84%
Recall| 85.71%
F1 Score| 85.27%
ROC-AUC| 92.84%

Project Structure

credit-card-fraud-detection/
│
├── frontend.py
├── main.ipynb
├── rf_smote_model.pkl
├── scaler.pkl
├── requirements.txt
└── README.md

Installation

git clone <repository-url>
cd credit-card-fraud-detection

pip install -r requirements.txt

streamlit run frontend.py

Usage

1. Launch the Streamlit application.
2. Upload a CSV file containing transaction data.
3. Click Predict.
4. View fraud predictions and probability scores.
5. Download prediction results.

Future Improvements

- FastAPI Integration
- Docker Deployment
- Cloud Deployment
- Real-Time Prediction API

Author

Gagan Goswami
B.Tech CSE (AI & Data Science)
Poornima University, Jaipur