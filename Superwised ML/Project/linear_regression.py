from common import load_data,split_data,preprocess_data , numeric_columns,categorical_columns
from sklearn.linear_model import LinearRegression

df = load_data()

x = df[numeric_columns + categorical_columns]
y = ["final_exam_score"]



model = LinearRegression()
