
import pandas as pd
from pathlib import Path

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import linear_kernel


# --------------------------------
# 1. Load datasets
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

# Combine movie information
df = movies.merge(
    movie_tags,
    on="movieId",
    how="left"
)

df["title"] = df["title"].fillna("")
df["genres"] = df["genres"].fillna("")
df["tag"] = df["tag"].fillna("")


# --------------------------------
# 3. Clean movie titles
# --------------------------------

df["clean_title"] = df["title"].str.replace(
    r"\s*\(\d{4}\)$",
    "",
    regex=True
)


# --------------------------------
# 4. Create separate TF-IDF models
# --------------------------------

# Movie title features
title_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    sublinear_tf=True
)

title_matrix = title_vectorizer.fit_transform(
    df["clean_title"]
)


# Genre features
genre_vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b[\w-]+\b"
)

genre_matrix = genre_vectorizer.fit_transform(
    df["genres"].str.replace("|", " ", regex=False)
)


# Tag features
tag_vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

tag_matrix = tag_vectorizer.fit_transform(
    df["tag"]
)


# --------------------------------
# 5. Combine feature matrices
# --------------------------------

combined_matrix = hstack([
    title_matrix * 1.0,
    genre_matrix * 0.7,
    tag_matrix * 1.3
])

# Normalize combined vectors
tfidf_matrix = normalize(combined_matrix)


# --------------------------------
# 6. Recommendation function
# --------------------------------

def recommend_movie(movie_name, top_n=8):

    movie_name = movie_name.strip()

    if not movie_name:
        return None

    # Exact title matching
    matched = df[
        df["title"].str.lower() == movie_name.lower()
    ]

    # Partial matching if exact title is unavailable
    if matched.empty:

        matched = df[
            df["title"].str.contains(
                movie_name,
                case=False,
                regex=False,
                na=False
            )
        ]

    if matched.empty:
        return None

    # Get matched movie index
    movie_index = matched.index[0]

    # Calculate similarity with all movies
    similarity_scores = linear_kernel(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    # Sort by similarity
    similar_movies = similarity_scores.argsort()[::-1]

    recommendations = []

    for index in similar_movies:

        if index == movie_index:
            continue

        score = similarity_scores[index]

        recommendations.append({
            "movieId": int(df.iloc[index]["movieId"]),
            "title": df.iloc[index]["title"],
            "genres": df.iloc[index]["genres"],
            "similarity": round(float(score), 4)
        })

        if len(recommendations) == top_n:
            break

    return {
        "searched_movie": df.iloc[movie_index]["title"],
        "recommendations": recommendations
    }
