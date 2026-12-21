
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


wcss = []  #why we take a list ?
 
# Try different numbers of clusters
for i in range(1, 11):

    model = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    model.fit(df)

    wcss.append(model.inertia_) #inertia_ is a predefine word for better number of cluster 

# # Plot the elbow graph
# plt.plot(range(1, 11), wcss, marker='o')

# plt.title('Elbow Method')
# plt.xlabel('Number of Clusters')
# plt.ylabel('WCSS')
# plt.show()

