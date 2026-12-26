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
#print(similar)

def recommended(movie_name):
    titles = data['title'].str.lower() == movie_name.lower()
    movie_index = data[titles].index

    if len(movie_name) == 0:
        return
    movie_index = movie_index[0]
    movie_scores = similar[movie_index]
    scores = list(enumerate(movie_scores))
    # Step 10: Sort movies by similarity score (highest first)
    # it caontain a tuple which have multiple things we want second which index is 1 so we use lambda func() to every movie detail is sort based by second thing
    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )
    recommended_movies = scores[1:4]
    # Step 12: Print recommended movie titles and scores
    for index, score in recommended_movies:

        movie_title = data.iloc[index]['title']

        print(movie_title)


recommended("Iron Man")
recommended("Titanic")
