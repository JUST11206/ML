import pandas as pd

data = pd.read_csv('recommended/data/ratings.csv')
# print(data.head())
# print(data.info())
# print(data.shape)

matrix = data.pivot_table(index="userId",columns="movieId",values="rating")
# print(matrix.shape)
# print(matrix.isnull().sum().sum())
# print(matrix.notnull().sum().sum())

# print(matrix.iloc[0])
# print(matrix.iloc[1])

# common = matrix.iloc[0].notna() & matrix.iloc[1].notna()

# print(matrix.iloc[0][common])
# print(matrix.iloc[1][common])

from sklearn.metrics.pairwise import cosine_similarity

# Replace missing ratings with 0 for this baseline
filled_matrix = matrix.fillna(0)

# Calculate similarity between all users
user_similarity = cosine_similarity(filled_matrix)

print(user_similarity.shape)

# Display similarity between first two users
print(user_similarity[0][1])


import numpy as np
# Get similarity scores of User 1
scores = user_similarity[0]

# Sort user indexes by similarity
similar_users = np.argsort(scores)[::-1]

# Display top 5 similar users, excluding User 1
for user_index in similar_users[1:4]:

    print(
        "User ID:", user_index + 1,
        "Similarity:", scores[user_index]
    )