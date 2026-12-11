import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


data = {
    'Name' : ["Aarushi","Ansh","Anas","Zoya","Saksham","Ayan"],
    'Income' : [5000,8000,10000,13000,15000,18000],
    'Spending' : [50,80,100,150,180,200],
    'Savings' : [1000,5000,8000,10000,13000,15000]
}

df = pd.DataFrame(data)

scaled_data = StandardScaler()

