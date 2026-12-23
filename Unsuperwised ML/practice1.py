"""
In this project we csn predict is that user can purchased or not 
base of the there age and salary 
we use logistic regression 
currently this is a basic we improve this further
"""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("Unsuperwised ML/LR.csv")
df = pd.DataFrame(data)
#print(df)
print(df.describe())
print(df.info())


x = pd.DataFrame(df[['Age' ,'Salary']])
y = df['Purchased']

x_train , x_test , y_train , y_test = train_test_split(x,y,random_state=42,test_size=0.2)

process = StandardScaler()

x_train = process.fit_transform(x_train) 
x_test = process.transform(x_test)

model = LogisticRegression()

model.fit(x_train,y_train)
y_pred = model.predict(x_test)
# print(y_pred)

#new Data
age = int(input("Enter your age: "))
salary = int(input("Enter your salary: "))

new_data = pd.DataFrame({
    'Age': [age],
    'Salary': [salary]
})

# print(new_data)

scaled_data_new = process.fit_transform(new_data)
res = model.predict(new_data.values)[0]
if res == 1:
    print("Yes , User can purchased")
else:
    print("No , User can purchased")