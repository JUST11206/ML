import pandas as pd
import matplotlib.pyplot as plt
#import seaborn as sns
data = pd.read_csv('Unsuperwised ML/practice.csv')
df = pd.DataFrame(data)
#print(df.head())
plt.figure(figsize=(6,4))
plt.scatter(df["annual_income"],df["spending_score"])
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.show()
