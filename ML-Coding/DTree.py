import numpy as np

class DecisionTree:
    def __init__(self,max_depth=None):
        self.max_depth=max_depth
    
    def fit(self,X,y):
        self.n_classes=len(np.unique(y))
        self.n_features=X.shape[1]
        self.tree_=self.grow_tree(X,y)
        
    def predict(self,X):
        return [self._predict(inputs) for inputs in X]
 
    def best_split(self,X,y):
        m=y.size
        if m<=1:
            return None,None
        num_parent=[np.sum(y==c) for c in range(self.n_classes)]
        best_gini=1.0-sum((n/m)**2 for n in num_parent)
        best_idx,best_thr=None,None
        for idx in range(self.n_features):
            thresholds,classes=zip(*sorted(zip(X[:,idx],y)))
            num_left=[0]*self.n_classes
            num_right=num_parent.copy()
            for i in range(1,m):
                c=classes[i-1]
                num_left[c]+=1
                num_right[c]-=1
                gini_left=1.0-sum((num_left[x]/(i))**2 for x in range(self.n_classes))
                gini_right=1.0-sum((num_right[x]/(m-i))**2 for x in range(self.n_classes))
                gini=(i*gini_left+(m-i)*gini_right)/m
                if thresholds[i]==thresholds[i-1]:
                    continue
                if gini<best_gini:
                    best_gini=gini
                    best_idx=idx
                    best_thr=(thresholds[i]+thresholds[i-1])/2
        return best_idx,best_thr
    
    def grow_tree(self,X,y,depth=0):
        numsamplesperclass=[np.sum(y==i) for i in range(self.n_classes)]
        predicted_class=np.argmax(numsamplesperclass)
        node=Node(predicted_class=predicted_class)
        if self.max_depth is None  or depth<self.max_depth:
            idx,thr=self.best_split(X,y)
            if idx is not None:
                indices_left=X[:,idx]<thr
                X_left,y_left=X[indices_left],y[indices_left]
                X_right,y_right=X[~indices_left],y[~indices_left]
                node.feature_idx=idx
                node.threshold=thr
                node.left=self.grow_tree(X_left,y_left,depth+1)
                node.right=self.grow_tree(X_right,y_right,depth+1)
        return node
    
    def _predict(self,inputs):
        node=self.tree_
        while node.left:
            if inputs[node.feature_idx]<node.threshold:
                node=node.left
            else:
                node=node.right
        return node.predicted_class
    
class Node:
    def __init__(self,*,predicted_class):
        self.predicted_class=predicted_class
        self.feature_idx=0
        self.threshold=0.0
        self.left=None
        self.right=None
    def is_leafNode(self):
        return self.left is None and self.right is None