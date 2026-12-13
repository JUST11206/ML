from sklearn.metrics import confusion_matrix

x = [1,0,0,1,1,0,1,0]  #input or testing data

y = [1,0,1,1,1,0,0, 1] #predict the result 

cm = confusion_matrix(x,y)
print(cm)

"""
 --> Output came everytime in 2D 
[[2 2]  ---> TN FP    , TN ->True Negtive, FP -> False Positive 
 [1 3]] ---> FN TP    , FN -> False Negative , TP -> True Positive
 
 
 """