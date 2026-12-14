
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Data read
data = pd.read_csv('Major Project/dataset.csv')

df = pd.DataFrame(data)

df.dropna(inplace=True)  # Remove null values


# ==========================================
# NEW: Define numerical and categorical columns
# ==========================================

numeric_columns = [
    "study_hours_per_day",
    "attendance_percent",
    "assignment_score",
    "previous_exam_score",
    "sleep_hours_per_day",
    "class_participation",
    "stress_level"
]

categorical_columns = [
    "internet_access",
    "study_method",
    "exam_difficulty",
    "extracurricular_activity",
    "parent_support",
    "school_type"
]


# ==========================================
# CHANGED: Include BOTH types of columns in X
# ==========================================

x = df[numeric_columns + categorical_columns]

y = df["final_exam_score"]


# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)


# ==========================================
# Numerical data scaling
# ==========================================

scalor = StandardScaler()

num_train = scalor.fit_transform(x_train[numeric_columns])
num_test = scalor.transform(x_test[numeric_columns])


# ==========================================
# NEW: Categorical data encoding
# ==========================================

c_train = x_train[categorical_columns]
c_test = x_test[categorical_columns]

encoder = OneHotEncoder(handle_unknown="ignore")

encoded_train = encoder.fit_transform(c_train)
encoded_test = encoder.transform(c_test)


# ==========================================
# NEW: Combine numerical + categorical data
# ==========================================

from scipy.sparse import hstack

x_train_final = hstack([num_train, encoded_train])
x_test_final = hstack([num_test, encoded_test])


# # Check shapes
# print("Training X:", x_train_final.shape)
# print("Testing X:", x_test_final.shape)
# print("Training Y:", y_train.shape)
# print("Testing Y:", y_test.shape)


# ==========================================
# CHANGED: Train model using combined data
# ==========================================

model = LinearRegression()

model.fit(x_train_final, y_train)

pred = model.predict(x_test_final)


# ==========================================
# Model evaluation
# ==========================================

print("\n--- Model Evaluation ---")

print("MAE:", mean_absolute_error(y_test, pred))
print("MSE:", mean_squared_error(y_test, pred))

print(
    "RMSE:",
    np.sqrt(mean_squared_error(y_test, pred))
)

print(
    "R2 Score:",
    r2_score(y_test, pred) * 100
)


#==========================================
#NEW: Predict score for a new student
#==========================================

name = input("Enter Student Name: ")

study = float(input("Study Time Per Day in hours: "))
attd = float(input("Attendance percentage: "))
asg = float(input("Assignment Score: "))
pys = float(input("Previous Exam Score: "))
sleep = float(input("Sleep Hours Per Day: "))
class_p = float(input("Class Participation (1-10): "))
stress = float(input("Stress Level (1-10): "))

internet = input("Internet Access (Yes/No): ")
method = input("Study Method: ")
difficulty = input("Exam Difficulty: ")
activity = input("Extracurricular Activity: ")
support = input("Parent Support: ")
school = input("School Type: ")

#CHANGED: Create a DataFrame with ALL training features
new_student = pd.DataFrame([{
    "study_hours_per_day": study,
    "attendance_percent": attd,
    "assignment_score": asg,
    "previous_exam_score": pys,
    "sleep_hours_per_day": sleep,
    "class_participation": class_p,
    "stress_level": stress,
    "internet_access": internet,
    "study_method": method,
    "exam_difficulty": difficulty,
    "extracurricular_activity": activity,
    "parent_support": support,
    "school_type": school
}])

#NEW: Apply the SAME fitted scaler and encoder
new_num = scalor.transform(new_student[numeric_columns])

new_cat = encoder.transform(new_student[categorical_columns])

#NEW: Combine both transformed inputs
new_x = hstack([new_num, new_cat])

#Predict
result = model.predict(new_x)[0]

print(f"{name} predicted score: {result:.2f}")