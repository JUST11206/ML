import pandas as pd

data = pd.read_csv('movies.csv')
# print(data.info())
# print(data)

#combine the features ?
data['features'] = data['genre'] + data['description']
# print(data['features'])

#text to vector or numbers using vectorizer or 
from sklearn.feature_extraction.text import TfidfVectorizer

tf = TfidfVectorizer()
matrix = tf.fit_transform(data['features'])
# print(matrix)

from sklearn.metrics.pairwise import cosine_similarity

similar = cosine_similarity(matrix)
print(similar)
