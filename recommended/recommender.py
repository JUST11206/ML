
import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Dataset paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Load datasets
movies = pd.read_csv(DATA_DIR / "movies.csv")
tags = pd.read_csv(DATA_DIR / "tags.csv")

# Combine tags for each movie
movie_tags = tags.groupby("movieId")["tag"].apply(
    lambda x: " ".join(x.astype(str))
).reset_index()

# Merge movie information
df = movies.merge(movie_tags, on="movieId", how="left")
df["tag"] = df["tag"].fillna("")

# Create features
df["features"] = (
    df["genres"].str.replace("|", " ", regex=False)
    + " " + df["tag"]
)

# TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["features"])

# Cosine similarity
similarity = cosine_similarity(tfidf_matrix)


def recommend_movie(movie_name, top_n=5):

    matched = df[
        df["title"].str.contains(
            movie_name, case=False, regex=False
        )
    ]

    if matched.empty:
        return None

    movie_index = matched.index[0]

    scores = list(enumerate(similarity[movie_index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommendations = []

    for index, score in scores:
        if index == movie_index:
            continue

        recommendations.append({
            "title": df.iloc[index]["title"],
            "similarity": round(float(score), 3),
            "genres": df.iloc[index]["genres"]
        })

        if len(recommendations) == top_n:
            break

    return {
        "searched_movie": df.iloc[movie_index]["title"],
        "recommendations": recommendations
    }
