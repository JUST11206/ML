import pandas as pd
from sklearn.preprocessing import StandardScaler,OneHotEncoder
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

#load dataset
data = pd.read_csv('Unsuperwised ML/practice2.csv')
df = pd.DataFrame(data)
df.dropna(inplace=True)
# print(df.head())
# print(df.info())
# print(df.describe())
# print(df.tail())
# print(df.info())

numeric_col = df[['age','annual_income_k','spending_score','purchase_frequency_monthly','average_order_value','membership_years']]
category_col = df[['gender' , 'city_tier','preferred_category','membership_type','payment_method']]

# print(numeric_col)
# print(category_col)

scalor = StandardScaler()
scaled_data = scalor.fit_transform(numeric_col)
#print(scaled_data.shape)

encoder = OneHotEncoder()#it return the sparse matrix we need to be convert into array using toarray() for themerge
encoded_data = encoder.fit_transform(category_col).toarray()  
#print(encoded_data.shape)

final_data = np.hstack((scaled_data,encoded_data))
#print(final_data)

final_df = pd.DataFrame(final_data)
final_df.dropna(inplace=True)

#first we do for the numeric columns only 
#thats why we use scaled_data

#number of cluster 
# temp = []
# for i in range(1,11):
#     cluster = KMeans(n_clusters=i,random_state=42,n_init=10)
#     cluster.fit(scaled_data)
#     temp.append(cluster.inertia_)

#Elbow graph
# plt.figure(figsize=(7,6))
# plt.plot(range(1,11),temp,marker = 'o')
# plt.xlabel('Number of cluster')
# plt.ylabel('Temp value')
# plt.title('Elbow Plot chart')
# plt.show()

#after see the graph we see the 4th number of cluster is decresing less value so we selected n_cluster  = 4

cluster = KMeans(n_clusters=4,random_state=42,n_init=10)
cluster.fit_predict(scaled_data)
centroid = cluster.cluster_centers_


pca = PCA(n_components=2)
pca_data = pca.fit_transform(scaled_data)
centroid_pca = pca.transform(centroid)
pca_df = pd.DataFrame(pca_data,columns=['Row','Col'])

#print(pca_df['Row'])
#print(pca_df['Col'])

# plt.scatter(pca_df['Row'],pca_df['Col'])
# plt.xlabel('Rows')
# plt.ylabel('Columns')
# plt.title('Scattor Chart')
# plt.show()


#now i checked for the category columns

# temp = []
# for i in range(1,11):
#     cluster = KMeans(n_clusters=i,random_state=42,n_init=10)
#     cluster.fit(encoded_data)
#     temp.append(cluster.inertia_)

#Elbow graph
# plt.figure(figsize=(7,6))
# plt.plot(range(1,11),temp,marker = 'o')
# plt.xlabel('Number of cluster')
# plt.ylabel('Temp value')
# plt.title('Elbow Plot chart for category')
# plt.show()

#we decide here n_cluster = 3
cluster_c = KMeans(n_clusters=3,random_state=42,n_init=10)
lables_cat = cluster_c.fit_predict(encoded_data)
df['Cluster'] = lables_cat
centroid_c = cluster_c.cluster_centers_

# pca_y = PCA(n_components=2)
# pca_data_c = pca_y.fit_transform(encoded_data)
# centroid_pca = pca_y.transform(centroid_c)
# pca_df_c = pd.DataFrame(pca_data_c,columns=['Row','Col'])

# #print(pca_df_c['Row'])
# #print(pca_df_c['Col'])



# plt.figure(figsize=(5,4))
# #plt.scatter(pca_df_c['Row'],pca_df_c['Col'])
# plt.scatter(
#     pca_data_c[:, 0],
#     pca_data_c[:, 1],
#     c=cluster_c.labels_
# )
# # Centroids
# plt.scatter(
#     centroid_pca[:, 0],
#     centroid_pca[:, 1],
#     color='red',
#     marker='X',
#     s=200,
#     label='Centroids'
# )
# plt.xlabel('Rows')
# plt.ylabel('Clumns')
# plt.grid(True)
# plt.legend()
# plt.show()

orig_df = final_df
#print(orig_df)

final_scaler = scalor.fit_transform(orig_df)
#print(final_scaler)

# temp = []
# for i in range(1,11):
#     fs = KMeans(n_clusters=i,random_state=42,n_init=10)
#     fs.fit(final_scaler)
#     temp.append(fs.inertia_)

# plt.plot(range(1,11),temp,marker = 'o')
# plt.xlabel('Rows')
# plt.ylabel('Columns')
# plt.title('Elbow plot')
# plt.legend()
# plt.show()

#we get n = 3

model = KMeans(n_clusters=3,random_state=42,n_init=10)
res = model.fit_predict(final_scaler)
df['Cluster_final'] = res
centroid_final = model.cluster_centers_

pca_final = PCA(n_components=2)
pca_data_c = pca_final.fit_transform(final_scaler)
centroid_pca_final = pca_final.transform(centroid_final)
pca_final_df = pd.DataFrame(pca_data_c,columns=['Row','Col'])

# print(pca_final_df['Row'])
# print(pca_final_df['Col'])

# Scatter plot
plt.figure(figsize=(10, 6))

plt.scatter(
    pca_final_df['Row'],
    pca_final_df['Col'],
    c=df['Cluster_final'],
    cmap='viridis',
    s=40
)

# Plot centroids
plt.scatter(
    centroid_pca_final[:, 0],
    centroid_pca_final[:, 1],
    color='red',
    marker='X',
    s=200,
    label='Centroids'
)

plt.xlabel('PCA 1')
plt.ylabel('PCA 2')
plt.title('KMeans Clustering with PCA')
plt.legend()
plt.show()