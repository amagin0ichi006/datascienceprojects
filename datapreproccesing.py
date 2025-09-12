import numpy as np;
import pandas as pd
from sklearn.model_selection import train_test_split






def datapreproccesing(csv_path = None):
    X_train, X_test, y_train, y_test = None, None, None, None
    if (csv_path):
        df = pd.read_csv(csv_path)
        df = df.dropna()
        df = df.select_dtypes(["number"])
        X = df.iloc[:, :-1] #dis is indpendent variable carries everything but the last row :-stands for all rows, d other side is columns- takes everything but last variable
        y = df.iloc[:, -1]#this is dependent variable this only takes d last variable

        correlated_set = set()
        correlation = X.corr()

        for i in range(len(correlation)):
            for j in range(i):
                if abs(correlation.iloc[i,j])> 0.8:
                    correlated_set.add(correlation.columns[i])

        X = X.drop(correlated_set, axis=1)

        X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.75, test_size=0.25, random_state=100)

        return X_train, X_test, y_train, y_test

