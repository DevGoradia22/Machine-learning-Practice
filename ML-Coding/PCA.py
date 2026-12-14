import numpy as np

def PCA(features:np.ndarray,n_components:int)-> tuple[np.ndarray,np.ndarray,np.ndarray]:#projected data, principle axes,explained variance
    x=np.asarray(features,dtype=np.float64)
    centered=x-x.mean(axis=0,keepdims=True)
    _,singular_values,right_vectors=np.linalg.svd(centered,full_matrices=False) 
    components=right_vectors[:n_components]
    transformed=centered @ components.T
    denom=max(x.shape[0]-1,1)
    explained_var=singular_values[:n_components]**2/denom
    return transformed,components,explained_var