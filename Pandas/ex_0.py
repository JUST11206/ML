import pandas as pd

# data = {
#     "Name": ["Ali", "Rahul", "Aman", "Sara", "Neha", "Rohit", "Priya", "Arjun"],
#     "Age": [20, 21, 19, 22, 20, 23, 21, 19],
#     "Course": ["CSE", "AI", "CSE", "AI", "DS", "CSE", "DS", "AI"],
#     "Marks": [85, 72, 91, 65, 78, 88, 95, 69],
#     "City": ["Meerut", "Delhi", "Meerut", "Noida", "Delhi", "Meerut", "Noida", "Delhi"]
# }
data = pd.read_excel('Excel.xlsx')
df = pd.DataFrame(data)

print(df)

print(df.head())
print(df.tail())
print(df.notnull())

print(df.fillna("None"))
print(df.dropna())
print(df)