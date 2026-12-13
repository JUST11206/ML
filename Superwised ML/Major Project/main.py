import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
#Data read
data = pd.read_csv('Major Project/dataset.csv')

df = pd.DataFrame(data)
df.dropna(inplace=True)  #remove null value using pandas func()

x = df[["study_hours_per_day","attendance_percent","assignment_score","class_participation","stress_level"]]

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
model = LinearRegression()


#trains the model
model.fit(scaled_data_x_train,y_train)
pred = model.predict(scaled_data_x_test)
# print(pred)

#Model Info
print("MAE:", mean_absolute_error(y_test, pred))
print("MSE:", mean_squared_error(y_test, pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
print("R2 Score:", r2_score(y_test, pred) *100) #in percentage
#predict the new user 