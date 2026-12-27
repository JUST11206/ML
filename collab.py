
import pandas as pd
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# STEP 1: Load datasets
# ==========================================

ratings = pd.read_csv("recommended/data/ratings.csv")
movies = pd.read_csv("recommended/data/movies.csv")


# ==========================================
# STEP 2: Create User-Movie Rating Matrix
# ==========================================

matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
)


# ==========================================
# STEP 3: Handle missing values
# ==========================================

filled_matrix = matrix.fillna(0)


# ==========================================
# STEP 4: Calculate User Similarity
# ==========================================

user_similarity = cosine_similarity(filled_matrix)


# ==========================================
# STEP 5: Select target user
# ==========================================

target_user = 1

# Get similarity scores of target user
scores = user_similarity[target_user - 1]

# Sort users by similarity
similar_users = np.argsort(scores)[::-1]

# Select top 5 similar users, excluding target user
top_users = similar_users[1:6]


# ==========================================
# STEP 6: Generate Recommendations
# ==========================================

target_ratings = matrix.loc[target_user]

# Find movies not rated by target user
unrated_movies = target_ratings.isna()

# Store weighted ratings for each movie
movie_scores = {}

for user_index in top_users:

    similar_user_id = user_index + 1

    # Get similarity score
    similarity_score = scores[user_index]

    # Get ratings of similar user
    similar_ratings = matrix.loc[similar_user_id]

    # Find movies rated by similar user
    rated_movies = similar_ratings.notna()

    # Find movies target user has not rated
    recommend_movies = unrated_movies & rated_movies

    # Get candidate movie ratings
    recommendations = similar_ratings[recommend_movies]

    # Calculate weighted rating contribution
    for movie_id, rating in recommendations.items():

        if movie_id not in movie_scores:
            movie_scores[movie_id] = [0, 0]

        movie_scores[movie_id][0] += rating * similarity_score
        movie_scores[movie_id][1] += similarity_score


# ==========================================
# STEP 7: Calculate Final Recommendation Score
# ==========================================

final_recommendations = []

for movie_id, values in movie_scores.items():

    weighted_sum = values[0]
    similarity_sum = values[1]

    if similarity_sum > 0:

        predicted_rating = weighted_sum / similarity_sum

        final_recommendations.append(
            (movie_id, predicted_rating)
        )


# ==========================================
# STEP 8: Sort Recommendations
# ==========================================

final_recommendations = sorted(
    final_recommendations,
    key=lambda x: x[1],
    reverse=True
)

# Select top 10 movies
top_recommendations = final_recommendations[:10]


# ==========================================
# STEP 9: Convert Movie IDs into Titles
# ==========================================

recommendations_df = pd.DataFrame(
    top_recommendations,
    columns=["movieId", "predicted_rating"]
)

recommendations_df = recommendations_df.merge(
    movies[["movieId", "title"]],
    on="movieId"
)

# Display results
print("\nTop 5 Similar Users:")

for user_index in top_users:
    print(
        "User ID:", user_index + 1,
        "| Similarity:", round(scores[user_index], 4)
    )

print("\nRecommended Movies for User", target_user)

print(
    recommendations_df[
        ["title", "predicted_rating"]
    ].to_string(index=False)
)
