
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load datasets
movies = pd.read_csv("recommended/data/movies.csv")
tags = pd.read_csv("recommended/data/tags.csv")

# 2. Prepare movie tags
movie_tags = tags.groupby("movieId")["tag"].apply(
    lambda x: " ".join(x.astype(str))
).reset_index()

# 3. Merge movies and tags
df = movies.merge(movie_tags, on="movieId", how="left")

# 4. Handle missing tags
df["tag"] = df["tag"].fillna("")

# 5. Prepare features
df["features"] = (
    df["genres"].str.replace("|", " ", regex=False) + " " +
    df["tag"]
)

# 6. Convert text into numerical vectors
tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(df["features"])

# 7. Calculate cosine similarity
similarity = cosine_similarity(tfidf_matrix)

# 8. Recommendation function
def recommend_movie(movie_name, top_n=5):

    matched = df[
        df["title"].str.contains(movie_name, case=False, regex=False)
    ]

    if matched.empty:
        print("Movie not found!")
        return

    movie_index = matched.index[0]

    scores = list(enumerate(similarity[movie_index]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    scores = scores[1:top_n + 1]

    print("\nRecommendations for:", df.iloc[movie_index]["title"])
    print("-" * 50)

    for index, score in scores:
        print(
            df.iloc[index]["title"],
            "| Similarity:",
            round(score, 3)
        )


# 9. Test the model
recommend_movie("Toy Story")
recommend_movie("Jumanji")
recommend_movie("Avengers")
