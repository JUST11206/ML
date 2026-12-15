from common import load_data,split_data,preprocess_data,numeric_columns,categorical_columns
from evaluation import classification_metrics
from sklearn.linear_model import LogisticRegression

df = load_data()

x = df[numeric_columns + categorical_columns]
y = df["pass_status"]

x_train , x_test , y_train,y_test = split_data(x,y)

x_train_final,x_test_final = preprocess_data(x_train,x_test)

model = LogisticRegression()

model.fit(x_train_final,y_train)

y_pred = model.predict(x_test_final)

classification_metrics(y_test,y_pred)

