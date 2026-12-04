from sklearn.linear_model import LogisticRegression

x = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]
y = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]  # Assuming a binary classification where 0 = Fail and 1 = Pass

model = LogisticRegression()
model.fit(x, y)

hours = input("Enter Study hours: ")

result = model.predict([[float(hours)]])

#To check model score or accuracy 
#print("model_score:", model.score(x, y))

if(result == 1):
    print("Predicted Result: Pass")
else:
    print("Predicted Result: Fail")
