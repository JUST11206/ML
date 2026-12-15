from common import load_data,split_data,preprocess_data , numeric_columns,categorical_columns
from sklearn.linear_model import LinearRegression
from evaluation import regression_metrics

df = load_data()

x = df[numeric_columns + categorical_columns]
y = df["final_exam_score"]

x_train,x_test,y_train,y_test = split_data(x,y)

x_train_final,x_test_final = preprocess_data(x_train,x_test)
model = LinearRegression()

model.fit(x_train_final,y_train)

y_pred = model.predict(x_test_final)
#print(y_pred)

regression_metrics(y_test, y_pred)
