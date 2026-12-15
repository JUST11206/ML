import pandas as pd
from sklearn.model_selection import train_test_split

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