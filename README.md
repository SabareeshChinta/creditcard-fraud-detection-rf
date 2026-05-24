# Credit Card Fraud Detection using Random Forest

## Project Overview
This project uses Machine Learning to detect fraudulent credit card transactions. The dataset contains normal and fraud transactions, and a Random Forest Classifier is used to identify suspicious transactions.

The main challenge in this project is that the dataset is highly imbalanced, where fraud transactions are very rare compared to normal transactions.

## Dataset
Dataset used: Credit Card Fraud Detection Dataset

Dataset details:
- Total transactions: 284,807
- Features: 30
- Fraud cases: 492
- Normal cases: 284,315

Fraud percentage:
- Fraud: 0.17%
- Normal: 99.83%

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Random Forest Classifier

## Steps Performed

1. Loaded the dataset using Pandas
2. Separated features and target variable
3. Split data into training and testing datasets
4. Used stratified sampling to preserve class distribution
5. Trained Random Forest model
6. Evaluated model using:
   - Confusion Matrix
   - Precision
   - Recall
   - F1 Score

## Model Training

Random Forest Parameters:

```python
rf = RandomForestClassifier(
    n_estimators=25,
    random_state=42,
)