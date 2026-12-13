import pandas as pd

data = pd.read_csv('Major Project/dataset.csv')

df = pd.DataFrame(data)
print(df)
print(df[["study_hours_per_day","final_exam_score"]])