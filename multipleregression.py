# #the last project or regression model was a simple way for us to get into the core concept of the real reality code 
# #reality will involve you having multiple predictors on hand not just only 1 but multiple 
# import pandas as pd# to analyze
# import statsmodels.api as sm # regression line
# import matplotlib.pyplot as mp# to plot your graph
# from sklearn.model_selection import  train_test_split #to seperate data
# import seaborn as sea

# pd.set_option('display.max_columns', None)

# data = pd.read_csv('EPL_Soccer_MLR_LR.csv')

# #descriptions of data
# data.info()

# print(data.describe())

# #correlation of data
# correlation = data.drop(['PlayerName', 'Club'], axis=1).corr() #axis 1 is column
# #print(correlation)

# #the variables am using with the response variable score =  minutetogoalratio, shotspergame, cost

# #check for multicollinearrity you use heatmaps for multicollinearity that involves seaborn

# hmp = sea.heatmap(correlation, annot= True) #annot = true helps display the number


# correlated = set()

# #this is to check which is highly correlated so u can chose one or make a clean decision
# print("test") # you will use range because that is d number of times it will iterate conceptually
# for i in range( len(correlation)):# giving u how many times u will loop
#       for j in range(i): #since is the same numbercuz its d columns number which is d same as row so it applies seamlessly
#         element = correlation.iloc[i,j]#to get the specified element the iloc make sure it iterates through the table getting that particular element i is columns j is row in numerics
#         if abs(element) > 0.9:
#             correlated.add(correlation.columns[i])
            
# print(f"this {correlated} is highly correlated")
      


# #apply d variables x-independent and y - dependent
# # X = data[['Cost',  'ShotsPerGame']]
# # Y = data['Score']

# #this is intrpreting of data and i have a certain feeling that categories of data might matter like it club but since its not in number we gotta make it one
# #we will be using clubs as we believe itll have influence and d inbuilt python function called set reason being itll make sure theres no redundant data
# club = set(data['Club']) #sets makes sure no duplicate are allowed 
# dummy = pd.get_dummies(data["Club"]).astype(int)#now its in number


# #add it to the table
# data2 = pd.concat([data,dummy], axis=1) # this is because your combining with other

# #new and improved variables with new data
# X = data2[['Cost',  'ShotsPerGame', 'CHE', 'LIV', 'MUN' ]]
# Y = data['Score']

# #trainandtestdata
# x_train, x_test, y_train, y_test = train_test_split(X,Y,train_size=0.75, test_size=0.25, random_state=100)
# #ols
   
# linearreg = sm.OLS(y_train,sm.add_constant(x_train)).fit()
# print(linearreg.params)
# print(linearreg.summary())

# #predict and plot predict makes use of d ols u trained d model with with actual training data
# #you use actual and predicted y because its multiple predictor variables
# y_test2 = linearreg.predict(sm.add_constant(x_test))

# # mp.scatter(y_test2,y_test)
# # mp.plot(y_test2, y_test,"g")
# # mp.show()

# #this plots the whole data to see which is ccorrelated 
# sea.pairplot(data)