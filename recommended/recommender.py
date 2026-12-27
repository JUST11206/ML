import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


# --------------------------------
# 1. Load dataset
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

movies = pd.read_csv(DATA_DIR / "movies.csv")
tags = pd.read_csv(DATA_DIR / "tags.csv")


# --------------------------------
# 2. Prepare movie tags
# --------------------------------

tags = tags.dropna(subset=["tag"])

movie_tags = tags.groupby("movieId")["tag"].apply(
    lambda x: " ".join(x.astype(str))
).reset_index()


# --------------------------------
# 3. Combine movie information
# --------------------------------

df = movies.merge(
    movie_tags,
    on="movieId",
    how="left"
)

df["genres"] = df["genres"].fillna("")
df["tag"] = df["tag"].fillna("")


# --------------------------------
# 4. Create movie features
# --------------------------------

df["features"] = (
    df["genres"].str.replace("|", " ", regex=False)
    + " "
    + df["tag"]
)


# --------------------------------
# 5. Convert text into TF-IDF vectors
# --------------------------------

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(df["features"])


# --------------------------------
# 6. Recommendation function
# --------------------------------

def recommend_movie(movie_name, top_n=8):

    # Find exact movie title first
    matched = df[
        df["title"].str.lower() == movie_name.lower()
    ]

    # If exact match is not found, try partial matching
    if matched.empty:

        matched = df[
            df["title"].str.contains(
                movie_name,
                case=False,
                regex=False
            )
        ]

    # Movie not found
    if matched.empty:
        return None

    # Get index of matched movie
    movie_index = matched.index[0]

    # Calculate similarity with all movies
    similarity_scores = linear_kernel(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    # Sort movie indexes by similarity score
    similar_movies = similarity_scores.argsort()[::-1]

    recommendations = []

    for index in similar_movies:

        # Skip the searched movie
        if index == movie_index:
            continue

        recommendations.append({
            "movieId": int(df.iloc[index]["movieId"]),
            "title": df.iloc[index]["title"],
            "genres": df.iloc[index]["genres"],
            "similarity": round(float(similarity_scores[index]), 3)
        })

        if len(recommendations) == top_n:
            break

    return {
        "searched_movie": df.iloc[movie_index]["title"],
        "recommendations": recommendations
    }