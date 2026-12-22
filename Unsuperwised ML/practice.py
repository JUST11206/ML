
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

"""
To check how many percentage we can loose our data or retain
we basically first check for each features and then its fixed the n_components according 
to which and what we want 
so we pass PCA() without components 
"""
# pca = PCA()
# res = pca.fit(sccaled_data)
# print(pca.explained_variance_ratio_)

#Now we after decide n_components we implemented 

pca = PCA(n_components=2) #i decide 2 components bcz i want to further see graphically represented 
pca_x =  pca.fit_transform(sccaled_data)
#print(pca_x.shape)  #1000 -->rows , 2 --> columns --> (1000,2)

#create pca output convert into df to work further 
pca_df = pd.DataFrame(pca_x , columns= ['PCA1' ,'PCA2'])
#print(pca_df.head())

# temp = []
# for i in range(1,11):
#     model = KMeans(n_clusters=i,random_state=42,n_init=10)
#     model.fit(pca_df)
#     temp.append(model.inertia_)  #insertia is a predefine attribute in sk-learn to store better result

# plt.figure(figsize = (7,6))
# plt.plot(range(1,11),temp,marker = 'o')
# plt.title('Elbow graph')
# plt.xlabel('Number of Cluster')
# plt.ylabel('CCSW')
# plt.show()

df_pca_x = pca_df[['PCA1','PCA2']]
model = KMeans(n_clusters=4 , random_state=42,n_init=10)
pca_df['Cluster'] =  model.fit_predict(df_pca_x)
# print(pca_df)

centroid = model.cluster_centers_
# print(centroid)

plt.scatter(pca_df['PCA1'],pca_df['PCA2'], c=pca_df['Cluster'],cmap='viridis') #here is add c ans cmap ?
plt.scatter(centroid[:, 0],centroid[:, 1],color='red',marker='X',s=200,label='Centroids') #here for the change color
plt.xlabel('PCA1')
plt.ylabel('PCA2')
plt.title('Scattor plot')
plt.show()