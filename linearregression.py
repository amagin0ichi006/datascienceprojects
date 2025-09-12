# the main puprpose of regression is simply to make a model to predict a response variable from a predictor variable
#this is a simplified way of doing it
# import pandas as pd # to read and convert the tables in excel to something python can use
# import matplotlib.pyplot as mp; # to plot graphs
# from sklearn.model_selection import train_test_split
# import statsmodels.api as sm


# pd.set_option('display.max_columns', None)  # Show all columns
# # pd.set_option('display.width', None)        # Use full terminal width





# file = pd.read_csv('EPL_Soccer_MLR_LR.csv')

# #details about the file
# file.info()
# file.describe()


# #correlation analysis
# #we do correlation analysis because thats usually the first step to find causations  or some variable that just relate

# ans = file.drop(['PlayerName', 'Club'], axis=1).corr() #only numbers so remove stuff dat aint number  rember axis deals with if its rows or columns axis=1 is column, axis=0 is row
# print(ans)


# #score and cost will be used
# x = file["Cost"]
# y = file['Score']

# mp.scatter(x,y)
# #mp.show()


# #we are using sklearn way to split the data
# x_train, x_test,y_train, y_test = train_test_split(x,y, train_size = 0.75, test_size = 0.25, random_state = 100)

# #we will use statmodel to regression

# #note in linearreg with stats model ols only does b1*x giving only b1 if you want b0 you have to add a parameter sm.add_constant(x) in the formula = y = B0 + B1x 
# #sm.add_conmstant(x) makes sure x is in there
# linearreg = sm.OLS(y_train,sm.add_constant(x_train)).fit()

# print("")
# print(linearreg.params)
# print("")
# print(linearreg.summary())

#y_train2 = linearreg.predict(sm.add_constant(x_train))# basically predict does B0+B1 *X_train 

# # #basic on training data

# # mp.scatter(x_train, y_train) # shows d scatter point d dots 
# # mp.plot(x_train, y_train2, 'g') # draws d line
# #mp.show()

# #basic on testing data
# #when you wanna test d data u predict u used your training model  on y
# # y_test2 = linearreg.predict(sm.add_constant(x_test))
# # mp.scatter(x_test, y_test)
# # mp.plot(x_test,y_test2, 'g' )
# # mp.show()


# # #you need to run diagnostics check 
# # #to do most diagnostics checks you need a residual how u do residuals is actual y - predicted y

# # predicted_y = linearreg.predict(sm.add_constant(x_train))
# # residuals = (y_train-predicted_y)

# # mp.scatter(x_train,residuals)
# # mp.show()

# # #normality assumption create a histogram with a box plot



# # #boxplot to check for outliers



#way 2
import numpy as np
from mlpipeline.metrics import mean_squared_error, r2score
from mlpipeline.datapreproccesing import datapreproccesing
import pandas as pd

class linearegression:
    def __init__(self, lr, n_iter, csv_path):
        self.lr = lr
        self.n_iter = n_iter
        self.csv_path = csv_path
        self.bias = None
        self.weights = None

    def fit(self, X,y):
        #first thing to do is use dat X.shape to assign your x and y basically but fundamnetally different into theshape seperated them into columns-features d (predictor) and rows -samples d data vector of features
        n_samples, n_features = X.shape
        #rows        #columns

        #parameter intialization
        self.weights = np.zeros(n_features) # this is b of bx
        self.bias = 0 #this is b0 of b0 or c

        #now you create a loop where evrything will be handled
        for i in range(self.n_iter):

            #predict
            y_pred = self.predict(X)


            #gradient prediction
            dw = np.dot(X.T,(y_pred -y))/n_samples #change in weight slope
            db = np.sum((y_pred-y))/n_samples #change in bias slope 


            #gradient descent by updating paramneters
            self.weights -= self.lr*dw
            self.bias -= self.lr *db


    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
    
    def Linearreg(self):
        X_train, X_test, y_train,y_test = datapreproccesing(self.csv_path)

        self.fit(X_train,y_train)

        #the fit i belieb=ve helps train d data now with d updated weights and bias u predict with test
        linear_predict = self.predict(X_test)

        print("MSE of linear model : " , mean_squared_error(y_test, linear_predict))
        print("R2 score off linear model: ", r2score(y_test, linear_predict))

        







if __name__ == "__main__":
    csv_path = "sourcefolder\inputfolder\EPL_Soccer_MLR_LR.csv"

    linearvariable = linearegression(lr=0.0001, n_iter=100, csv_path=csv_path)
    linearvariable.Linearreg()
