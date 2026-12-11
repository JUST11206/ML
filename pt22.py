import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


data = {
    'Name' : ["Aarushi","Ansh","Anas","Zoya","Saksham","Ayan"],
    'Age' : [5,8,10,13,15,18],
    'Spending' : [50,80,100,150,180,200]
}

df = pd.DataFrame(data)
