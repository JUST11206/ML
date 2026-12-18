from sklearn.cluster import KMeans
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np 

data = {
    'customer': ["Aarushi","Ansh","Anas","Saksham","Mayank","Ayan"],
    'Age': [18,20,25,30,18,20],
    'Spending' : [100,140,200,250,300,270]
}

df = pd.DataFrame(data)

x = df[['Age','Spending']]

model  = KMeans(n_clusters=2,random_state=42,n_init=10)

df['Group'] = model.fit_predict(x)

print(df)


# #Visualize using matplotlib ?

plt.figure(figsize=(6,5))
for group in df['Group'].unique():
    group_data = df[df['Group']==group]
    plt.scatter(group_data['Age'],group_data['Spending'],label =f'Group {group}')


plt.xlabel('Age')
plt.ylabel('Spending Score')
plt.title("Group Clustering")
plt.legend()
plt.grid(True)
plt.show()