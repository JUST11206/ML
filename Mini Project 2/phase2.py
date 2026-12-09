import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error  , mean_squared_error ,r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import numpy as np


df = pd.read_csv("Mini Project 2/ds.csv")

"""
_______________________________________________________________________________________________

Encode the Category data 
"""

# print("Study Methods:", df["study_method"].unique())

# print("Exam Difficulty:", df["exam_difficulty"].unique())

# print("Internet Access:", df["internet_access"].unique())

# print("Extracurricular:", df["extracurricular_activities"].unique())

#creating opbject

encoder = OneHotEncoder()

e_data = encoder.fit_transform(df[["study_method", "exam_difficulty"]])
# print(encoder.get_feature_names_out())
# print(e_data)


#Take both data and merge them sunig concanatation () 
encoded_df = pd.DataFrame(e_data.toarray(),columns=encoder.get_feature_names_out())
numeric_df = df[["study_hours_per_day","attendance_percent","assignment_score"]]

x = pd.concat([encoded_df,numeric_df], axis=1)

y = df[["final_exam_score"]]

#split data

x_train,x_test , y_train,y_test = train_test_split(x,y,test_size=.2,random_state=42)

#train model again
model = LinearRegression()
model.fit(x_train,y_train)

prd = model.predict(x_test)

print("MAE:", mean_absolute_error(y_test, prd))
print("MSE:", mean_squared_error(y_test, prd))
print("RMSE:", np.sqrt(mean_squared_error(y_test, prd)))
print("R2 Score:", r2_score(y_test, prd))