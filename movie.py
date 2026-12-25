import pandas as pd

# data = pd.read_csv('movies.csv')
# df = pd.DataFrame(data)
# df.dropna(inplace=True)
# print(df.head())
# print(df.info())

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load dataset
df = pd.read_csv("movies.csv")

# 2. Combine genre and description
df["features"] = df["genre"] + " " + df["description"]

# 3. Convert text into numerical vectors
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["features"])

# 4. Calculate similarity between movies
similarity = cosine_similarity(tfidf_matrix)

# 5. Recommendation function
def recommend_movie(movie_name):

    movie_index = df[df["title"].str.lower() == movie_name.lower()].index

    if len(movie_index) == 0:
        print("Movie not found!")
        return

    movie_index = movie_index[0]

    scores = list(enumerate(similarity[movie_index]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    scores = scores[1:4]

    print(f"\nMovies recommended for {movie_name}:\n")

    for index, score in scores:
        print(df.iloc[index]["title"], "-", round(score, 3))


# 6. Test the model
recommend_movie("Iron Man")
recommend_movie("Titanic")

