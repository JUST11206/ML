import pandas as pd
import numpy as np

data = pd.read_csv('Major Project/dataset.csv')

df = pd.DataFrame(data)
print(df.dropna())