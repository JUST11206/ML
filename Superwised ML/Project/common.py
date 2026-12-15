import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from scipy.sparse import hstack
numeric_columns = [
    "study_hours_per_day",
    "attendance_percent",
    "assignment_score",
    "previous_exam_score",
    "sleep_hours_per_day",
    "class_participation",
    "stress_level"
]

categorical_columns = [
    "internet_access",
    "study_method",
    "exam_difficulty",
    "extracurricular_activity",
    "parent_support",
    "school_type"
]

def load_data():
    df = pd.read_csv('Major Project/dataset.csv')
    df.dropna(inplace=True)
    return df

def split_data(x,y):
    return train_test_split(x,y,test_size=0.2,random_state=42)

def preprocess_data(x_train,x_test):

    scalor = StandardScaler()

    num_train = scalor.fit_transform(x_train[numeric_columns])
    num_test = scalor.transform(x_test[numeric_columns])

    encoder = OneHotEncoder(handle_unknown="ignore")

    cat_train = encoder.fit_transform(x_train[categorical_columns])
    cat_test = encoder.transform(x_test[categorical_columns])

    x_train_final = hstack([num_train,cat_train])
    x_test_final = hstack([num_test,cat_test])

    return x_train_final,x_test_final
