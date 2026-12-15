import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack
#Data read
data = pd.read_csv('Major Project/dataset.csv')

df = pd.DataFrame(data)
df.dropna(inplace=True)  #remove null value using pandas func()

x = df[["study_hours_per_day","attendance_percent","assignment_score","previous_exam_score", "sleep_hours_per_day" ,"class_participation","stress_level"]]

y = df["final_exam_score"]
# print(y.head())
# print(x.head())
# print(scaled_data)

x_train , x_test ,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

# print(x_train.head())
# print(x_test.head())

#scaled data to better prediction
#object or machine creating #we use fit_transform() to scaled data
scalor = StandardScaler()

scaled_data_x_train = scalor.fit_transform(x_train)
scaled_data_x_test = scalor.transform(x_test)
# print(scaled_data_x_train)
# print(scaled_data_x_test)



#Creating machine or object 
#Linear Regresssion ALgo
model = LinearRegression()


#trains the model
model.fit(scaled_data_x_train,y_train)
pred = model.predict(scaled_data_x_test)
# print(pred)

# #Model Info
# print("MAE:", mean_absolute_error(y_test, pred))
# print("MSE:", mean_squared_error(y_test, pred))
# print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
# print("R2 Score:", r2_score(y_test, pred) *100) #in percentage

"""

#predict the new user 
#Take input from users 
# name = input("Enter Student Name :")
# study = float(input("Study Time Per Day in hour:"))
# attd = float(input("Enter Attendence in percentage :"))
# asg = float(input("Enter Assignment Score in percentage :"))
# pys = float(input("Enter Previous Exam Score in percentage:"))
# sleep = float(input("Enter Sleep hour in Per Day :"))
# class_p = float(input("Enter Class Activity from 1 to 10 :"))
# stress = float(input("Enter Stress Level between 1 to 10 :"))

# new_x = pd.DataFrame([{
#     "study_hours_per_day": study,
#     "attendance_percent": attd,
#     "assignment_score": asg,
#     "previous_exam_score" : pys,
#     "sleep_hours_per_day" : sleep,
#     "class_participation": class_p,
#     "stress_level": stress
# }])
# #Learns from user data
# scaled_new = scalor.transform(new_x)
# res = model.predict(scaled_new)[0]
# print(f"{name} predicted score: {res:.2f}")
"""

"""
#now we will trains again model using category or other columns 
#Encoder machine or object

#new DATASETS
"""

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

#new datasets now whole sheet working columns 
x = df[numeric_columns + categorical_columns]

y = df["final_exam_score"]


# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

#split data
c_train = x_train[categorical_columns]
c_test = x_test[categorical_columns]

#data scaling 
num_train = scalor.fit_transform(x_train[numeric_columns])
num_test = scalor.transform(x_test[numeric_columns])


"""
# ==========================================
# NEW: Categorical data encoding
# ==========================================

"""
encoder = OneHotEncoder(handle_unknown="ignore")

encoded_train = encoder.fit_transform(c_train)
encoded_test = encoder.transform(c_test)


x_train_final = hstack([num_train, encoded_train])
x_test_final = hstack([num_test, encoded_test])


# model = LinearRegression()

model.fit(x_train_final, y_train)

pred = model.predict(x_test_final)
# print(pred)

# #Model Info
# print("MAE:", mean_absolute_error(y_test, pred))
# print("MSE:", mean_squared_error(y_test, pred))
# print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
# print("R2 Score:", r2_score(y_test, pred) *100)

"""
Another Algo of ML
Logistic regression
"""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

y_class = df["pass_status"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y_class, test_size=0.2, random_state=42
)

c_train = x_train[categorical_columns]
c_test = x_test[categorical_columns]
 
num_train = scalor.fit_transform(x_train[numeric_columns])
num_test = scalor.transform(x_test[numeric_columns])

encoded_train = encoder.fit_transform(c_train)
encoded_test = encoder.transform(c_test)

x_train_final = hstack([num_train, encoded_train])
x_test_final = hstack([num_test, encoded_test])

model1 = LogisticRegression(max_iter=1000)

model1.fit(x_train_final, y_train)

pred_class = model1.predict(x_test_final)

"""
#Logistic REgression
#WE use final x_Test as a x
"""

# # Predict Pass or Fail for a New Student

# name = input("Enter Student Name: ")

# study = float(input("Study Hours Per Day: "))
# attd = float(input("Attendance Percentage: "))
# asg = float(input("Assignment Score: "))
# pys = float(input("Previous Exam Score: "))
# sleep = float(input("Sleep Hours Per Day: "))
# class_p = float(input("Class Participation (0-10): "))
# stress = float(input("Stress Level (1-10): "))

# internet = input("Internet Access (Yes/No): ")
# method = input("Study Method: ")
# difficulty = input("Exam Difficulty: ")
# activity = input("Extracurricular Activity (Yes/No): ")
# support = input("Parent Support: ")
# school = input("School Type: ")


# # Prediction
# result = model1.predict(x_train_final)[0]

# print(f"{name} Predicted Result: {result}")

from sklearn.tree import DecisionTreeClassifier

model2 = DecisionTreeClassifier()
a
model2.fit(x_train_final,y_train)
res = model2.predict(x_test_final)
print(res)
from sklearn.metrics import confusion_matrix,classification_report
print("Accuracy:", accuracy_score(y_test, res))
print("Confusion Matrix:\n", confusion_matrix(y_test, res))
print("Report:\n", classification_report(y_test, res))