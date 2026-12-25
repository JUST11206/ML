import pandas as pd

movies = pd.read_csv('recommended/data/movies.csv')
tags = pd.read_csv('recommended/data/tags.csv')
ratings = pd.read_csv('recommended/data/ratings.csv')


# Explore movies
print("MOVIES DATA")
print(movies.head())
print(movies.shape)
print(movies.info())

# Explore ratings
print("\nRATINGS DATA")
print(ratings.head())
print(ratings.shape)

# Explore tags
print("\nTAGS DATA")
print(tags.head())
print(tags.shape)