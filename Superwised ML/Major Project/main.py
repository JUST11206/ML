import pandas as pd
import numpy as np
#Data read
data = pd.read_csv('Major Project/dataset.csv')

df = pd.DataFrame(data)
new_df = df.dropna()

print(new_df)
print(new_df.info())
