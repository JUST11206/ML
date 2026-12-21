import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA



data = pd.read_csv('Unsuperwised ML/practice.csv')
df = pd.DataFrame(data)
#print(df.head())

scalor = StandardScaler()
sccaled_data = scalor.fit_transform(df)
#print(sccaled_data)

pca = PCA()
res = pca.fit(sccaled_data)
print(pca.explained_variance_ratio_)



# model = KMeans(n_clusters=5,random_state=42,n_init=10)
# df['Group'] =  model.fit_predict(df)

# print(df)

# wcss = []

# # Try different numbers of clusters
# for i in range(1, 11):

#     model = KMeans(
#         n_clusters=i,
#         random_state=42,
#         n_init=10
#     )

#     model.fit(df)

#     wcss.append(model.inertia_) #inertia_ is a predefine word for better number of cluster 

# # Plot the elbow graph
# plt.plot(range(1, 11), wcss, marker='o')

# plt.title('Elbow Method')
# plt.xlabel('Number of Clusters')
# plt.ylabel('WCSS')
# plt.show()

