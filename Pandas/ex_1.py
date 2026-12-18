import matplotlib.pyplot as plt

students = ["A", "B", "C", "D", "E"]
marks = [55, 72, 88, 91, 64]
plt.bar(students, marks)

plt.xlabel("Students")
plt.ylabel("Marks")
plt.title("Student Marks")

plt.show()