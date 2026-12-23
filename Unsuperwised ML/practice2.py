import pandas as pd
from sklearn.preprocessing import StandardScaler,OneHotEncoder
import numpy as np
#load dataset
data = pd.read_csv('Unsuperwised ML/practice2.csv')
df = pd.DataFrame(data)
df.dropna(inplace=True)
# print(df.head())
# print(df.info())
# print(df.describe())
# print(df.tail())
# print(df.info())

numeric_col = df[['age','annual_income_k','spending_score','purchase_frequency_monthly','average_order_value','membership_years']]
category_col = df[['gender' , 'city_tier','preferred_category','membership_type','payment_method']]

# print(numeric_col)
# print(category_col)

scalor = StandardScaler()
scaled_data = scalor.fit_transform(numeric_col)
print(scaled_data.shape)

encoder = OneHotEncoder()#it return the sparse matrix we need to be convert into array using toarray() for themerge
encoded_data = encoder.fit_transform(category_col).toarray()  
print(encoded_data.shape)

final_data = np.hstack((scaled_data,encoded_data))
#print(final_data)

final_df = pd.DataFrame(final_data)
final_df.dropna(inplace=True)

