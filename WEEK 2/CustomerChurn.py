
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# STEP 1: LOAD DATASET

data = pd.read_csv('Telco-Customer-Churn.csv')

print('Shape:', data.shape)
print(data.head())
print(data.info())


# STEP 2: DATA CLEANING

data = data.drop('customerID', axis=1)

data['TotalCharges'] = pd.to_numeric(
    data['TotalCharges'], errors='coerce'
)

data = data.drop_duplicates()

data = data.dropna(
    subset=['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']
)


# STEP 3: FEATURE SELECTION AND TARGET

features = [
    'tenure', 'MonthlyCharges', 'TotalCharges',
    'Contract', 'InternetService', 'PaymentMethod',
    'OnlineSecurity', 'TechSupport', 'PaperlessBilling'
]

X = data[features].copy()
y = data['Churn'].map({'Yes': 1, 'No': 0})


# STEP 4: ONE-HOT ENCODING

X_enc = pd.get_dummies(X, drop_first=True)


# STEP 5: TRAIN-TEST SPLITTING

X_train, X_test, y_train, y_test = train_test_split(
    X_enc, y, test_size=0.2,
    random_state=42, stratify=y
)


# STEP 6: SCALING NUMERICAL COLUMNS

scaler = StandardScaler()

cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

X_train[cols] = scaler.fit_transform(X_train[cols])
X_test[cols] = scaler.transform(X_test[cols])


# STEP 7: MODEL TRAINING

model = LogisticRegression(
    max_iter=1000, random_state=42
)

model.fit(X_train, y_train)

print('Intercept:', model.intercept_[0])
print('Coefficients:', model.coef_[0])


# STEP 8: PREDICTIONS

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

result = pd.DataFrame({
    'Actual Churn': y_test.values,
    'Predicted Churn': y_pred,
    'Churn Probability': np.round(y_prob, 3)
})

print(result.head(10))


# STEP 9: MODEL EVALUATION

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f'Accuracy: {acc:.2%}')
print('Confusion Matrix:\n', cm)
print(classification_report(y_test, y_pred))


# STEP 10: NEW CUSTOMER PREDICTION

new_cust = pd.DataFrame([{
    'tenure': 3,
    'MonthlyCharges': 85.0,
    'TotalCharges': 255.0,
    'Contract': 'Month-to-month',
    'InternetService': 'Fiber optic',
    'PaymentMethod': 'Electronic check',
    'OnlineSecurity': 'No',
    'TechSupport': 'No',
    'PaperlessBilling': 'Yes'
}])

new_enc = pd.get_dummies(
    new_cust, drop_first=True
).reindex(
    columns=X_enc.columns,
    fill_value=0
)

new_enc[cols] = scaler.transform(new_enc[cols])

print(
    "Prediction for new customer (1=Churn, 0=No Churn):",
    model.predict(new_enc)
)

print(
    "Churn Probability:",
    model.predict_proba(new_enc)[0][1]
)
