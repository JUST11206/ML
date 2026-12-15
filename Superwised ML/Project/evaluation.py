import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

def regression_metrics(y_test, y_pred):

    print("MAE:", mean_absolute_error(y_test, y_pred))

    print("MSE:", mean_squared_error(y_test, y_pred))

    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

    print("R2 Score:", r2_score(y_test, y_pred))


def classification_metrics(y_test, y_pred):

    print("Accuracy:", accuracy_score(y_test, y_pred))

    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    print("Classification Report:\n",
          classification_report(y_test, y_pred, zero_division=0))