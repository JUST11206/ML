import pandas as pd
import numpy as np
#Data read
data = pd.read_csv('Major Project/dataset.csv')

df = pd.DataFrame(data)
new_df = df.dropna()

x = df[["study_hours_per_day","attendance_percent","assignment_score","class_participation","stress_level"]]

y = df[["final_exam_score"]]
print(y.head())
print(x.head())
