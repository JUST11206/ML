import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error  , mean_squared_error ,r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import numpy as np
#import matplotlib.pyplot as plt


"""
_______________________________________________________________________________________________
Load dataset from csv file 
we are use only numeric columns as a simple program
category clumns need to be convert or encodeing to program sklearn
sklearn does not contain directly it use -->

from sklearn.preprocessing import OneHotEncoder

"""

df = pd.read_csv("Mini Project 2/ds.csv")

x = df[["study_hours_per_day","attendance_percent","assignment_score"]]

y = df[["final_exam_score"]]

"""

_______________________________________________________________________________________________
We must be use split data into two category 
train data  ---> x_train , y_train
test data   ---> x_test , y_test
to make it accuracatable model 

"""

# x_train,x_test,y_train , y_test = train_test_split(x,y,test_size = .2,random_state = 42)

# #model object
 
# model = LinearRegression()

# model.fit(x_train,y_train)

"""
_______________________________________________________________________________________________
Now evaluate the model 
Find the MAE , MSE , RMSE  ,Model Accuracy (r2_score)
We import these class or method
from sklearn.metrics import mean_absolute_error  , mean_squared_error ,r2_score

"""
# y_pred = model.predict(x_test)

# mae = mean_absolute_error(y_test,y_pred)
# mse = mean_squared_error(y_test,y_pred)
# rmse = np.sqrt(mse)
# r_score = r2_score(y_test,y_pred)
# accuracy = model.score(x_test,y_test) #it check both test and evaluate the accuracy


# print("Model INFO")
# print("Mean Absolute Error :",mae) #Arthmetic mean of difference
# print("Mean Sqared Absolute Error :",mse)
# print("Root Mean Sqared Absolute Error :",mae)  #S.D of sigma -D
# print("Accuracy:", r_score)


"""
_______________________________________________________________________________________________
New Students Prediction
predict the result 
using predic() function 

"""

# print("New Students Prediction :")
# new = input("Enter Your Name :")

# study_time = float(input("Enter study time per day :"))
# attendence = float(input("Enter your Attendence in percentage :"))
# asg_score = float(input("Enter your assignment score :"))
# result = model.predict([[study_time,attendence,asg_score]]).round(2)[0][0]

# print(f"{new} Marks be the {result}")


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