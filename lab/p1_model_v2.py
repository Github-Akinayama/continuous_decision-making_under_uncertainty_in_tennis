"""Frozen P1 and matched direct predictor. Labels are never passed to predict."""
import numpy as np
EDGES=np.array([(0,1),(1,2),(2,3),(3,4),(3,5),(5,6),(6,7),(7,8),(3,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)])
def lengths(x):
 return np.linalg.norm(x[:,:,EDGES[:,0]]-x[:,:,EDGES[:,1]],axis=-1,keepdims=True)
def project(h,y):
 target=lengths(h[:,[-1]])
 degree=np.bincount(EDGES.ravel())[None,None,:,None]
 for _ in range(2):
  step=np.zeros_like(y)
  for idx,(a,b) in enumerate(EDGES):
   v=y[:,:,b]-y[:,:,a]
   dist=np.linalg.norm(v,axis=-1,keepdims=True)
   delta=.25*(dist-target[:,:,idx])*v/np.maximum(dist,1e-8)
   step[:,:,a]+=delta;step[:,:,b]-=delta
  y=y+step/degree
 return y
def fit_direct(tr):
 h,u,y=tr
 def flatten(h,u):return np.c_[h.reshape(len(h),-1),u]
 x=flatten(h,u);mu=x.mean(0);sd=x.std(0)+1e-6
 W=np.random.default_rng(42).normal(size=(x.shape[1],128))/np.sqrt(x.shape[1])
 def feature(x):
  z=(x-mu)/sd
  return np.c_[z,np.tanh(np.einsum('ij,jk->ik',z,W))]
 phi=feature(x);center=phi.mean(0);scale=phi.std(0)+1e-6
 z=(phi-center)/scale
 target=(y-h[:,[-1]]).reshape(len(h),-1);b=target.mean(0)
 beta=np.linalg.solve(np.einsum('ni,nj->ij',z,z)+100*np.eye(z.shape[1]),np.einsum('ni,nj->ij',z,target-b))
 def predict(h,u):
  z=(feature(flatten(h,u))-center)/scale
  return h[:,[-1]]+(np.einsum('ij,jk->ik',z,beta)+b).reshape(-1,34,21,3)
 return predict
def fit(tr):
 direct=fit_direct(tr)
 def predict(h,u):return project(h,direct(h,u))
 predict.direct=direct
 return predict
fit_p1=fit
