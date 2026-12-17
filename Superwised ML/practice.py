import pandas as pd

#load data

df = pd.read_csv('practice.csv')
#print(df)

df.dropna(inplace=True)
df.notnull()
df.head()
df.tail()

print(df)