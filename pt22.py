import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


data = {
    'Age' : [15,20,25,30,35,45],
    'Income' : [5000,8000,10000,13000,15000,18000],
    'Spending' : [50,80,100,150,180,200],
    'Savings' : [1000,5000,8000,10000,13000,15000]
}

df = pd.DataFrame(data)

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_data)

pca_df = pd.DataFrame(pca_result,columns=['PCA1','PCA2'])
print(pca_df)

# explained_variance = pca.explained_variance_ratio_
# print("Variance captured by each PCA componext: ")
# print(np.round(explained_variance * 100,2))

plt.figure(figsize=(8,6))
plt.scatter(pca_df['PCA1'],pca_df['PCA2'],color='black', s=80)
plt.title("PCA projection (2D view)")
plt.xlabel('PCA1 main label')
plt.ylabel('PCA2 minor pattern')
plt.grid(True)
plt.show()

