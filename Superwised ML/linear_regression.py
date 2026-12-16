
import pandas as pd
from sklearn.linear_model import LinearRegression

# Read Excel
df = pd.read_excel("c1.xlsx")

# Create model
model = LinearRegression()

# Extract input and output
x = df[["hours"]]
y = df["score"]

#Train model using fit() function
model.fit(x,y)

# Take user input
user = float(input("Enter Study hours: "))

# Predict
result = model.predict([[user]]).round(2)

print("Predicted Exam Score:", result[0])


# Test model
print("Model Accuracy (R2):", model.score(x,y) * 100)
