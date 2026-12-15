from common import load_data,split_data,preprocess_data , numeric_columns,categorical_columns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import numpy as np
df = load_data()

x = df[numeric_columns + categorical_columns]
y = df["final_exam_score"]

x_train,x_test,y_train,y_test = split_data(x,y)

x_train_final,x_test_final = preprocess_data(x_train,x_test)
model = LinearRegression()

model.fit(x_train_final,y_train)

y_pred = model.predict(x_test_final)
#print(y_pred)

print("Mean Absolute error :",mean_absolute_error(y_test,y_pred))
print("Mean Sqared error :",mean_squared_error(y_test,y_pred))
print("Root Mean Absolute error :",np.sqrt(mean_squared_error(y_test,y_pred)))
print("R2 Score :",r2_score(y_test,y_pred) *100)

