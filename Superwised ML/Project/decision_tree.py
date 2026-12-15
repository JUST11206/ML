
from common import (
    load_data,
    split_data,
    preprocess_data,
    numeric_columns,
    categorical_columns
)

from evaluation import classification_metrics

from sklearn.tree import DecisionTreeClassifier


# Load dataset
df = load_data()

# Select features and target
X = df[numeric_columns + categorical_columns]
y = df["pass_status"]

# Split data
x_train, x_test, y_train, y_test = split_data(X, y)

# Preprocess data
x_train_final, x_test_final = preprocess_data(x_train, x_test)

# Create model
model = DecisionTreeClassifier(random_state=42)

# Train model
model.fit(x_train_final, y_train)

# Predict
y_pred = model.predict(x_test_final)

# Evaluate
classification_metrics(y_test, y_pred)
