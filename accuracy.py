from sklearn.metrics import accuracy_score, precision_score , recall_score , f1_score

#accuracy --> accuracy of the model   --> predict data / total data
#precision --> actual score of the model---> actual data / total data
#recall  --> falling of the model  -->
#f1_score --> evaluate precision and recall  --> 

#data to predict 

x = [1,0,0,1,1,0,1,0]  #input or testing data

y = [1,0,1,1,1,0,0, 1] #predict the result 

print("Accuracy :",accuracy_score(x,y))
print("Precision :",precision_score(x,y))
print("Recall :",recall_score(x,y))
print("F1 score :",f1_score(x,y))

