#lasso regression is just linearregression but with a penalty... for  its more stricter because it low-key just removes d weight
import numpy as np
from mlpipeline.metrics import mean_squared_error, r2score
from mlpipeline.datapreproccesing import datapreproccesing
import pandas as pd
class lassoregression:
    def __init__(self, alpha, lr, n_iter,csv_path):
        self.alpha = alpha
        self.lr = lr
        self.csv_path = csv_path
        self.n_iter = n_iter
        self.weights = None
        self.bias = None


    def fit(self, X, y):
        #x - is all the columns but score after removing d highly correlated one predicted
        # y is just score d response dependent variable hence why ikts bare used except in actual
        n_samples, n_features = X.shape
        #rows       #columns
        #initialize 
        self.weights = np.zeros(n_features)
        self.bias = 0

        for i in range(self.n_iter):
            y_pred = self.predict(X)

            #gradient it affects d gradient like change 
            #cost loss= mse + alpha * /W/
            # d(cost)/dw = is what gives u d current dw 
            dw = (-(2 * np.dot(X.T,(y_pred - y )) + (self.alpha))) / n_samples 
            db = -2 * np.sum((y_pred-y))/n_samples

            #gradient descent
            self.weights -= self.lr * dw
            self.bias -= self.lr * db



    def predict(self, X):
        return np.dot(X,self.weights )+ self.bias
    

    def lassoreg(self):
        X_train, X_test, y_train, y_test = datapreproccesing(self.csv_path)
        self.fit(X_train, y_train)

        lass_predict = self.predict(X_test)
        print("MSE of lasso model : " , mean_squared_error(y_test, lass_predict))
        print("R2 score off lasso model: ", r2score(y_test, lass_predict))

if __name__ == "__main__":
    csv_path = "inputfolder/EPL_Soccer_MLR_LR.csv"
    lasso = lassoregression(alpha= 0.1,lr=0.0001, n_iter=100, csv_path=csv_path)