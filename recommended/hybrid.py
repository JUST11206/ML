
import pandas as pd

from recommender import recommend_movie
from collaborative import recommend_for_user


# --------------------------------
# 1. Hybrid Recommendation Function
# --------------------------------

def hybrid_recommend(
    movie_name,
    user_id,
    top_n=8,
    content_weight=0.5,
    collaborative_weight=0.5
):

    # Get content-based recommendations
    content_result = recommend_movie(
        movie_name,
        top_n=50
    )

    # Get collaborative recommendations
    collaborative_result = recommend_for_user(
        user_id,
        top_n=50
    )

    # Check whether the searched movie exists
    if content_result is None:
        return None

    # Convert recommendations into DataFrames
    content_df = pd.DataFrame(
        content_result["recommendations"]
    )

    collaborative_df = pd.DataFrame(
        collaborative_result["recommendations"]
    )

    # --------------------------------
    # 2. Normalize Content Scores
    # --------------------------------

    if not content_df.empty:

        max_score = content_df["similarity"].max()

        if max_score > 0:
            content_df["content_score"] = (
                content_df["similarity"] / max_score
            )
        else:
            content_df["content_score"] = 0

    # --------------------------------
    # 3. Normalize Collaborative Scores
    # --------------------------------

    if not collaborative_df.empty:

        collaborative_df["collaborative_score"] = (
            (collaborative_df["predicted_rating"] - 1) / 4
        )

    # --------------------------------
    # 4. Merge Both Recommendation Lists
    # --------------------------------

    if content_df.empty and collaborative_df.empty:
        return {
            "searched_movie": content_result["searched_movie"],
            "user_id": int(user_id),
            "recommendations": []
        }

    hybrid_df = pd.merge(
        content_df[["movieId", "content_score"]]
        if not content_df.empty
        else pd.DataFrame(columns=["movieId", "content_score"]),

        collaborative_df[["movieId", "collaborative_score"]]
        if not collaborative_df.empty
        else pd.DataFrame(columns=["movieId", "collaborative_score"]),

        on="movieId",
        how="outer"
    )

    # --------------------------------
    # 5. Fill Missing Scores
    # --------------------------------

    hybrid_df["content_score"] = (
        hybrid_df["content_score"].fillna(0)
    )

    hybrid_df["collaborative_score"] = (
        hybrid_df["collaborative_score"].fillna(0)
    )

    # --------------------------------
    # 6. Calculate Hybrid Score
    # --------------------------------

    hybrid_df["hybrid_score"] = (
        content_weight * hybrid_df["content_score"]
        +
        collaborative_weight * hybrid_df["collaborative_score"]
    )

    # --------------------------------
    # 7. Add Movie Information
    # --------------------------------

    from pathlib import Path

    BASE_DIR = Path(__file__).resolve().parent
    movies = pd.read_csv(BASE_DIR / "data" / "movies.csv")

    hybrid_df = hybrid_df.merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )

    # Remove searched movie if it appears
    hybrid_df = hybrid_df[
        hybrid_df["title"].str.lower()
        != content_result["searched_movie"].lower()
    ]

    # Sort by hybrid score
    hybrid_df = hybrid_df.sort_values(
        by="hybrid_score",
        ascending=False
    )

    # Select top recommendations
    hybrid_df = hybrid_df.head(top_n)

    return {
        "searched_movie": content_result["searched_movie"],
        "user_id": int(user_id),
        "recommendations": hybrid_df.to_dict(orient="records")
    }
