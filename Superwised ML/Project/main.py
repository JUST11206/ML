from linear_regression import train_model as linear_model
from logistic_regression import train_model as logistic_model
from decision_tree import train_model as tree_model

print("===== STUDENT ML PROJECT =====")
print("1. Linear Regression - Marks Prediction")
print("2. Logistic Regression - Pass/Fail")
print("3. Decision Tree - Pass/Fail")

choice = input("Choose Algorithm: ")

if choice == "1":
    model = linear_model()

elif choice == "2":
    model = logistic_model()

elif choice == "3":
    model = tree_model()

else:
    print("Invalid Choice")