
import pandas as pd
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------
# 1. Load datasets
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

ratings = pd.read_csv(DATA_DIR / "ratings.csv")
movies = pd.read_csv(DATA_DIR / "movies.csv")


# --------------------------------
# 2. Create User-Movie Rating Matrix
# --------------------------------

user_movie_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)


# --------------------------------
# 3. Calculate User Similarity
# --------------------------------

filled_matrix = user_movie_matrix.fillna(0)

user_similarity = cosine_similarity(filled_matrix)


# --------------------------------
# 4. Recommendation Function
# --------------------------------

def recommend_for_user(user_id, top_n=8, similar_users_count=20):

    # Check whether user exists
    if user_id not in user_movie_matrix.index:
        return None

    # Get target user's index
    user_index = user_movie_matrix.index.get_loc(user_id)

    # Get similarity scores for this user
    similarity_scores = user_similarity[user_index]

    # Sort users by similarity
    similar_user_indices = similarity_scores.argsort()[::-1]

    # Store weighted movie ratings
    movie_scores = {}

    # Select top similar users
    selected_users = similar_user_indices[1:similar_users_count + 1]

    # Movies already rated by target user
    target_ratings = user_movie_matrix.loc[user_id]

    for similar_index in selected_users:

        # Get actual user ID
        similar_user_id = user_movie_matrix.index[similar_index]

        # Similarity between target and similar user
        similarity = similarity_scores[similar_index]

        # Ignore zero or negative similarity
        if similarity <= 0:
            continue

        # Ratings of similar user
        similar_ratings = user_movie_matrix.loc[similar_user_id]

        # Find movies not rated by target user
        # but rated by similar user
        for movie_id, rating in similar_ratings.items():

            if pd.isna(rating):
                continue

            if pd.notna(target_ratings[movie_id]):
                continue

            # Calculate weighted rating
            if movie_id not in movie_scores:
                movie_scores[movie_id] = [0, 0]

            movie_scores[movie_id][0] += rating * similarity
            movie_scores[movie_id][1] += similarity

    # --------------------------------
    # 5. Calculate Predicted Ratings
    # --------------------------------

    recommendations = []

    for movie_id, values in movie_scores.items():

        weighted_sum = values[0]
        similarity_sum = values[1]

        if similarity_sum == 0:
            continue

        predicted_rating = weighted_sum / similarity_sum

        recommendations.append({
            "movieId": int(movie_id),
            "predicted_rating": round(float(predicted_rating), 3)
        })

    # Sort by predicted rating
    recommendations.sort(
        key=lambda x: x["predicted_rating"],
        reverse=True
    )

    # Select top recommendations
    recommendations = recommendations[:top_n]

    # Add movie titles and genres
    recommendations_df = pd.DataFrame(recommendations)

    if recommendations_df.empty:
        return {
            "user_id": int(user_id),
            "recommendations": []
        }

    recommendations_df = recommendations_df.merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )

    return {
        "user_id": int(user_id),
        "recommendations": recommendations_df.to_dict(orient="records")
    }
