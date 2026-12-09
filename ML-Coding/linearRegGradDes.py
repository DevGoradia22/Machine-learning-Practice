from __future__ import annotations
import numpy as np
def linear_reg_grad_des(features:np.ndarray, targets:np.ndarray,*,learning_rate=0.05, steps: int=1000)->tuple[np.ndarray,float]:#output is bias and weights
    x=np.asarray(features,dtype=np.float64)
    y=np.asarray(targets,dtype=np.float64)
    if x.ndim!=2 or not x.size or not np.all(np.isfinite(x)):#checks if all the values are finite and not null
        return ValueError('features must be stored in non empty finite matrix')
    if y.shape!=(x.shape[0],) or not np.all(np.isfinite(y)):
        return ValueError('number of rows in y should match with x and should be finite values')
    if learning_rate<0 or steps<1:
        return ValueError("inappropriate learning rate or steps")

    weights=np.zeros(x.shape[1],dtype=np.float64)
    bias=0
    for _ in range(steps):
        errors=x@weights+bias - y 
        weights-=learning_rate*(2.0/x.shape[0])*(x.T@errors)
        bias-=learning_rate*2.0*(float(errors.mean()))
        return weights,bias