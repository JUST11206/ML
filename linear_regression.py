
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Create model
model = LinearRegression()

# Read Excel
df = pd.read_excel("c1.xlsx")

# Extract input and output
x = df[["study_hours"]]
y = df["exam_score"]

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42
)

# Train model
model.fit(x_train, y_train)

# Test model
#print("Model Accuracy (R2):", model.score(x_test, y_test))

# Take user input
user = float(input("Enter Study hours: "))

# Predict
result = model.predict([[user]])

print("Predicted Exam Score:", result[0])
