
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pandas as pd

data = {
    "hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "score": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
}

df = pd.DataFrame(data)

# print("Original DataFrame:")
# print(df)

# Create scaler objects
standard_scaler = StandardScaler()
minmax_scaler = MinMaxScaler()

# Demonstrate scaling
standard_scaled = standard_scaler.fit_transform(df)
minmax_scaled = minmax_scaler.fit_transform(df)

# print("\nStandard Scaled DataFrame:")
# print(pd.DataFrame(standard_scaled, columns=df.columns))

# print("\nMinMax Scaled DataFrame:")
# print(pd.DataFrame(minmax_scaled, columns=df.columns))

# Separate input and output
x = df[["hours"]]
y = df["score"]

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Create a separate scaler for model training
scaler = StandardScaler()

# Scale training and testing inputs
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Create and train model
model = LinearRegression()
model.fit(x_train_scaled, y_train)

# Test model on existing test data
predictions = model.predict(x_test_scaled)

# print("\nActual Scores:", y_test.values)
# print("Predicted Scores:", predictions)

# Take new input from user
new_hours = float(input("\nEnter study hours: "))

new_data = pd.DataFrame({
    "hours": [new_hours]
})

# Scale new input using the same scaler
new_data_scaled = scaler.transform(new_data)

# Predict score
predicted_score = model.predict(new_data_scaled)

print("Study Hours:", new_hours)
print("Predicted Score:", predicted_score[0])
