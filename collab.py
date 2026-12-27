import pandas as pd

data = pd.read_csv('recommended/data/ratings.csv')
# print(data.head())
# print(data.info())
# print(data.shape)

matrix = data.pivot_table(index="userId",columns="movieId",values="rating")
# print(matrix.shape)