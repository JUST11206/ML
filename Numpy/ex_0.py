import numpy as np
"""
This is a numpy program file
NumPy stands for Numerical Python.
NumPy is a Python library used for working with arrays.

"""
#1D array

# arr = np.array([1,2,3,4,5])
# print(arr)
# print(type(arr)) #this is a type a function for check its type
# print(arr[0]) 

# arr1 = [1,2,4]
# arrn = np.array(arr1)
# print(arrn)
# arr2 = np.array(42)
# print(type(arr2))

# arr3 = np.array([[1, 2, 3], [4, 5, 6]])
# print("This is 2D array\n",arr3)
# arr4 = np.array([[[1, 2, 3], [4, 5, 6]], [[1, 2, 2], [4, 7, 6]]])
# print(arr4)
# indexing in array 
# indexing is a address to access each value , its start from zero to n-1
# print(arr4[0,0])
# print(arr4[0,1])
# print(arr4[0,0,0])
# print(arr4[0,0,1])
# print(arr4[0,0,2])
# print(arr4[1,0,1])

value = [100,110,120,130,140,150,15,145]

arr = np.array(value)

average = np.mean(value)
print(average)

sum = np.sum(value)
print(sum)

max = np.max(value)
print(max)

argmax = np.argmax(value) # ?
print(argmax)

# min = np.min(value)
# print(min)

# median = np.median(value)
# print(median)

# standard = np.std(value)
# print(standard)
