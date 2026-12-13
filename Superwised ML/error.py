from sklearn.metrics import mean_absolute_error , mean_squared_error
import numpy as np

x = [90,60,80,100]  # actual data
y = [85,70,70,95]   # pridic data by machine 

"""
here is difference comes 
so it is have some differences value 

d = [5,20,5,20] 

calculate mse -->   sigma d / n
here n is number of result or data 

let find MAE--->    (5+20+5+20) / 4 == xx

let find MSE -->    (5^2 + 20^2 + 5^2 + 20^2) / 4 == xx

let find RMSE -->  
"""

mae = mean_absolute_error(x,y)
mse = mean_squared_error(x,y)
rmse = np.sqrt(mse)

print("Mean Absolute Error :",mae)
print("Mean Sqared Error :",mse)
print("Root Mean Sqared Error :",rmse)