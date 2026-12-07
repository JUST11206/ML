from sklearn.linear_model import LogisticRegression

x = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]] #study 
y = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]  # Assuming a binary classification where 0 = Fail and 1 = Pass

#here x is a study hours 
#here y is a result 
# 0 means Fail and 1 means Pass
model = LogisticRegression()

model.fit(x, y)  #This is a  fit () function to learn our model from x and y

hours = input("Enter Study hours: ")

result = model.predict([[float(hours)]])  #predict() is used to predict the output 

#To check model score or accuracy 
#print("model_score:", model.score(x, y))

if(result == 1):
    print("Predicted Result: Pass")
else:
    print("Predicted Result: Fail")
