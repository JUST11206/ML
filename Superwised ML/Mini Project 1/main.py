
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Load Excel dataset
file_path = Path(__file__).parent / "ds.xlsx"
data = pd.read_excel(file_path)

# 2. Select input and output columns
X = data[['study_hours']]
y = data['exam_score']

# 3. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict on test data
y_pred = model.predict(X_test)

# 6. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n----- MODEL EVALUATION -----")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("Accuracy (R²):", round(model.score(X_test, y_test), 2))

# 7. Take user input
print("\n----- EXAM SCORE PREDICTION -----")

user = float(input("Enter study hours: "))

# 8. Predict expected exam score
user_data = pd.DataFrame({
    'study_hours': [user]
})

result = model.predict(user_data)

print("Expected Exam Score:", round(result[0], 2))

# 9. Display Linear Regression equation
print("\n----- LINEAR REGRESSION EQUATION -----")
print(f"y = {model.coef_[0]:.2f}x + {model.intercept_:.2f}")
