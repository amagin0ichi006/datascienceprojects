import numpy as np;


def mean_squared_error(y_test, y_pred):
    #train dem errors-actual - predicted
    return np.mean((y_test-y_pred)**2)

def r2score(y_test, y_pred):
    corr_matrix = np.corrcoef(y_test, y_pred)
    corr = corr_matrix[0,1]
    return corr**2

