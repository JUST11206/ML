import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
#Data read
data = pd.read_csv('Major Project/dataset.csv')

df = pd.DataFrame(data)
new_df = df.dropna()

x = df[["study_hours_per_day","attendance_percent","assignment_score","class_participation","stress_level"]]

y = df[["final_exam_score"]]
print(y.head())
print(x.head())

x_train , x_test ,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

print(x_train.head())
print(x_test.head())
