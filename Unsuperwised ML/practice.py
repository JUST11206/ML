import pandas as pd
#import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
data = pd.read_csv('Unsuperwised ML/practice.csv')
df = pd.DataFrame(data)
#print(df.head())

model = KMeans(n_clusters=5,random_state=42,n_init=10)
df['Group'] =  model.fit_predict(df)

print(df)
