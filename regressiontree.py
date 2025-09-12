#decision tree
from mlpipeline.metrics import mean_squared_error
import numpy as np
import pandas as pd
from mlpipeline.datapreproccesing import datapreproccesing
class RegressionTree:
    #for x should d columns be in a list that might be where trees recursively perate lowkey...
    def __init__(self, X = None, y = None, min_split = None, maxm_depth = None, depth = None, node_type = None, rule = None):
        self.X = X
        self.y = y

        # this is setting a default parameter incase the user does not do such cuz its "None" meaning it will pass through it
        self.min_split = min_split if min_split else 10
        self.maxm_depth = maxm_depth if maxm_depth else 5
        self.depth = depth if depth else 5
        self.node = node_type if node_type else "root" #for debugging purposes tells u where d node begins from like why we assigned root but u can assign anything u want but its for positional sequencing
        self.rule = rule if rule else ""
        
        #initializing features(columns) and left nd right
        self.features = self.X.columns #this are the column name dat will help split it into categories like age, income, or so
        self.left = None
        self.right = None

        #AND LOTS OF Other fun stuff to intitialize
        self.bestfeatures = None #the single bestfeature that gives the least mean squared error
        self.bestvalues = None #the value it gives

        self.no_samples = len(self.y)

        #calc mean of y remeber in trees d mean of d response is d predicted value 
        self.y_mean = np.mean(self.y)

        #calculating impurity(MSE)
        self.mse = mean_squared_error(self.y, self.y_mean )

        #residual 
        self.residual = self.y - self.y_mean


    def mov_avg_mean(self, array, numbers):
        return np.convolve(array, np.ones(numbers), "valid")/numbers
    
    def best_split_calc(self): #its a tuple apparently what a tuple again?
        bestfeature, bestvalue = None, None
        df = self.X.copy()
        df["y"]= self.y
        #all of this is just to form a table of features-age,income,heaight , with d response variable y to easily split it
        
        impurity = self.mse

        for features in self.features:
            Xdf = df.dropna().sort_values(features)
            Xmean = self.mov_avg_mean(Xdf[features].unique(), 2)


            for value in Xmean:

                leftreey = Xdf[Xdf[features]<value]["y"].values #finds d values in d table daTS smaller and ["y"] picks up dat value nd .value turn them into raw values from d table instead of it in d row
                rightreey = Xdf[Xdf[features]>= value ]["y"].values


                #calculating d mjean and residuals for left and right subtree
                left_treemean = np.mean(leftreey)
                right_treemean = np.mean(rightreey)
                left_treeresidual = leftreey - left_treemean
                right_treeresidual = rightreey - right_treemean

                totalresidual = np.concatenate((left_treeresidual, right_treeresidual))#concatenate adds d array together
                impurity_split = np.mean(totalresidual**2) #mean does everything lowkey

                if(impurity_split< impurity): # checking both the impurity
                    bestfeature = features
                    bestvalue = value
                    impurity = impurity_split

        return bestfeature, bestvalue
    

    
    def grow_tree_recursive(self):
        df = self.X.copy()
        df["y"] = self.y

        if (self.depth < self.maxm_depth and self.no_samples >= self.min_split ):
            cur_bestfeature, cur_bestvalue = self.best_split_calc()


            if cur_bestfeature is not None:
                self.bestfeatures =cur_bestfeature
                self.bestvalues = cur_bestvalue

                leftsubtree = df[df[cur_bestfeature]< cur_bestvalue].copy()
                rightsubtree = df[df[cur_bestfeature] >= cur_bestvalue].copy()


            #building the left child and the right chi;d

            left_node = RegressionTree(
                leftsubtree[self.features],
                leftsubtree["y"].values.tolist(),
                depth = self.depth + 1,
                maxm_depth= self.maxm_depth,
                min_split=self.min_split,
                node_type= "left-node",
                rule = f"{self.bestfeatures} <= {round(self.bestvalues,4)}"

            )

            self.left = left_node
            self.left.grow_tree_recursive()



            right_node = RegressionTree(
                rightsubtree[self.features],
                rightsubtree["y"].values.tolist(),
                depth = self.depth + 1,
                maxm_depth= self.maxm_depth,
                min_split=self.min_split,
                node_type= "right-node",
                rule = f"{self.bestfeatures} <= {round(self.bestvalues,4)}"

            )
            self.right = right_node
            self.grow_tree_recursive()

        #display option
        tree_width = 4
        # Calculate indentation based on depth
        constant = int(self.depth * tree_width ** 1.5)
        indent = "-" * constant

        # Display node type or splitting rule
        if self.node_type.lower() == "root":
            print("ROOT")
        else:
            print(f"|{indent} Rule for splitting: {self.rule}")

        # Display node stats
        print(f"{' ' * constant}| MSE: {round(self.mse, 3)}")
        print(f"{' ' * constant}| Samples: {self.n_samples}")
        print(f"{' ' * constant}| Prediction: {round(self.y_mean, 3)}")

        # Recursively display children
        if self.left:
            self.left.display(tree_width)
        if self.right:
            self.right.display(tree_width)

            
            

if __name__ == '__main__':
    csv_path = 'sourcefolder/EPL_Soccer_MLR_LR.csv'

    # Splitting data into train and test
    X_train, X_test, y_train, y_test = datapreproccesing(csv_path)

    # Generating root node
    root_node = RegressionTree(X_train, y_train, maxm_depth=2, min_split=3)
    root_node.grow_tree_recursive()






"""we have a lot of paramters like splits residuals mean BUT d main goal or d core concept is to split d data category into various data groups and make sure d 
   data points in those data groups are close to the mean, like imagine tryna guess someones age your safe off guessing the average age like in a normal curve most people 
   are 30 right? so guess 30 but what if someones 80 dats quite far from d mean but if we split d data and we have a category of 50 and we find someone der 80 isnt that far anymore 
   now is it? dats d main goal 



   chatgpt defintiton
   "We’ve got a lot of parameters like splits, residuals, and means, but the main goal — the core concept — is to split the data into smaller groups where the values 
   are closer to each other, especially closer to their own local mean.For example, if you're trying to guess someone’s age, and all you know is the overall 
   average age is 30, you’ll guess 30. But if someone is actually 80, that’s a huge miss. Now imagine if you split the data into a group where ages 
    are mostly around 50. If someone in that group is 80, it’s not that far off anymore. The prediction got better just because we grouped similar data together.
    that’s the main purpose of a regression tree — keep splitting until each group (node) has values that are close to their local mean, reducing error."


    random note on my own i just realized the grow_tree_recursive was what did everything to like build it how it should d other function d first part is d nitty gritty 
    part of it den it builds on d last one
"""