from mlpipeline.lassoregression import lassoregression
from mlpipeline.linearregression import linearegression
from mlpipeline.regressiontree import RegressionTree
from mlpipeline.datapreproccesing import datapreproccesing
from mlpipeline.ridgeregression import ridgeregression
import pickle as pk# used to save trained models

class Engineclass:
    def __init__(self, csv_path, model_savepath):
        self.csv_path = csv_path #initiates d model
        self.model_savepath = model_savepath

    def main(self, type="linear"):
        if type == "linear":
            model = linearegression(lr=0.0001, n_iter=100, csv_path=csv_path)
            model.Linearreg()
            pk.dump(model, open(self.model_savepath +"linear-model", "wb" )) #supposed to save it in the output file not doing its job
            
        elif type == "lasso":
            model = lassoregression(alpha= 0.1,lr=0.0001, n_iter=100, csv_path=csv_path)
            model.lassoreg()
            pk.dump(model, open(self.model_savepath +"lassomodel", "wb" ))
        elif type == "ridge":
            model = ridgeregression(alpha= 0.1,lr=0.0001, n_iter=100, csv_path=csv_path)
            model.RR()
            pk.dump(model,open(self.model_savepath + "ridge regression", "wb"))
        elif type =="regression_tree":
            X_train, X_test, y_train, y_test = datapreproccesing(self.csv_path)
            model =  RegressionTree(X_train, y_train, maxm_depth=2, min_split=3)
            model.grow_tree_recursive()
            pk.dump(model,open(self.model_savepath + "regression-tree", "wb"))
            




if __name__ == "__main__":     #makes sure code is only ran when ran directly in the file not when imported in another file
    csv_path = 'sourcefolder/EPL_Soccer_MLR_LR.csv'
    model_savepath = 'outputfolder' #where d model will be saved
    eng_obj = Engineclass(csv_path,model_savepath)

    #.main runs d file
        # Run linear regression
    eng_obj.main(type="regression_tree")



#in all structure of datascience files it is divided into three
#input folder - deals with rawdata
#outputfolder - deals with the rtesults of the data
#sourcefolder - where the main code is and is divided into 2 folders main nd d other one which is model