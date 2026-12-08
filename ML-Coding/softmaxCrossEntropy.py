from __future__ import annotations
import numpy as np
def softmax(logits:np.ndarray())->np.ndarray: # type: ignore
    values=np.asarray(logits,dtype=np.float64)
    if values.ndim==0:#if the value given is a number and not multiple numbers
        raise ValueError('logits must have one dimension')
    shifted=values-values.max(axis=-1,keepdims=True)# subtract by max value to avoid scaling issue in exponent
    exponentials=np.exp(shifted)
    return exponentials/exponentials.sum(axis=-1,keepdims=True)
#sum with axis=-1 returns sum along rows in [] format
# keepdims=True keeps the output as [[][]] as sum of each row separately
def cross_entropy(logits:np.ndarray,targets:np.ndarray)->float:
    scores=np.asarray(logits,dtype=np.float32)
    labels=np.asarray(targets)
    if scores.ndim!=2 or labels.shape!=(scores.shape[0],):
         raise ValueError('expected 2d logits and 1 d target array')
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError('targets must contain classes')
    
    if np.any((labels<0)|(labels>=scores.shape[1])):
        raise ValueError("target classes are out of bound")
    
    shifted=scores-scores.max(axis=1,keepdims=True)
    logprob=shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))
    return (-logprob[np.arrange(scores.shape[0]),labels].mean())