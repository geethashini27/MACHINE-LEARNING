
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# STEP 1: LOAD DATASET
data = pd.read_csv("superstore.csv", encoding="latin1")

print("First Five Records:")
print(data.head())

# STEP 2: UNDERSTAND DATASET
print("\nDataset Shape:", data.shape)
print("\nColumns:", data.columns)
data.info()
print(data.describe())

# STEP 3: DATA CLEANING
data = data.drop_duplicates()

data['Quantity'] = pd.to_numeric(
    data['Quantity'], errors='coerce')
data['Discount'] = pd.to_numeric(
    data['Discount'], errors='coerce')
data['Sales'] = pd.to_numeric(
    data['Sales'], errors='coerce')

data = data.dropna(
    subset=['Quantity', 'Discount', 'Sales'])

data = data[
    (data['Quantity'] > 0) &
    (data['Discount'] >= 0) &
    (data['Sales'] >= 0)
]

print("\nShape After Cleaning:", data.shape)

# STEP 4: FEATURE SELECTION
X = data[['Quantity', 'Discount']]
y = data['Sales']

# STEP 5: TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# STEP 6: CREATE MODEL
model = LinearRegression()

# STEP 7: TRAIN MODEL
model.fit(X_train, y_train)

print("\nModel Training Completed!")
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

# STEP 8: PREDICTION
y_pred = model.predict(X_test)

print("\nPredicted Sales:")
print(y_pred[:10])

# STEP 9: ACTUAL VS PREDICTED
result = pd.DataFrame({
    'Actual Sales': y_test.values,
    'Predicted Sales': y_pred
})

print("\nActual vs Predicted Sales:")
print(result.head(10))

# STEP 10: MODEL EVALUATION
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# STEP 11: VISUALIZATION
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()

# STEP 12: NEW ORDER PREDICTION
new_order = pd.DataFrame({
    'Quantity': [5],
    'Discount': [0.10]
})

predicted_sales = model.predict(new_order)

print("\nNew Order Details:")
print(new_order)
print("Predicted Sales:", predicted_sales[0])
