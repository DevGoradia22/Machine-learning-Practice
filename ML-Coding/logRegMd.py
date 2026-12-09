import numpy as np 
import random
n,k,p=800,8,3
X=np.random.random([n,k])
W=np.random.random([k,p])
y=np.random.randint(p,size=(1,n))
max_itr=5000
alpha=0.01
lamda=0.01

def F(X,W):
    return np.matmul(X,W)
def H(F):
    return 1/1+np.exp(-F)
def cost(y_est,y):
    E-=(1/n)*(np.sum(y*np.log(y_est)+(1-y)*np.log(1-y_est)))+np.linalg.norm(W,2)
    return E,np.sum(np.argmax(y_est,1)==y)/n
def gradient(y_est,y,X):
    return (1/n)*(np.matmul(X.T,(y_est-y))+ lamda*2*W)

def fit(W,X,Y, max_iter,alpha):
    for i in range(max_iter):
        Fx=F(X,W)
        Y_est=H(Fx)
        E,c=cost(Y_est,Y)
        Wg=gradient(Y_est,Y,X)
        W=W-alpha*Wg
        if i%1000==0:
            print(E,c)
    return W,Y_est

