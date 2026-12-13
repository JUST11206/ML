from sklearn.neighbors import KNeighborsClassifier

#Data
x = [[100,7] ,[200,7.5] , [250,8] , [300,8.5] ,[330,9] , [360,9.5]] # [weight , size]

y = [0,0,0,1,1,1]  # 0 = Apple , 1 = Orange

model = KNeighborsClassifier(n_neighbors=3)

#learn model
model.fit(x,y)

#Take input from user 
weight = float(input("Enter Weight of fruits in Gram:"))
size = float(input("Enter size of fruits in CM :"))

prediction = model.predict([[weight,size]])[0] # [0] -> = index of result 0 or 1
#print(prediction)

if(prediction == 0):
    print("This is a Apple")
else:
    print("This is a Orange")
    