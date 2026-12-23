"""Offline report acquisition, fixed update. Run from repository root."""
import numpy as np,pandas as pd
from pathlib import Path
from threadpoolctl import threadpool_limits
threadpool_limits(1)
O=Path('lab/out')
pack=np.load('data/pose_windows.npz')
idx=np.lexsort((pack['trial'],pack['vp']))
v,t,w=[pack[k][idx] for k in ['vp','trial','window']]
v=v.astype(str)
d=pd.read_csv('data/all_data.csv').set_index(['vp','trial'])
a=np.array([{'left':1,'right':-1}[d.at[key,'side_played']] for key in zip(v,t)])
x=w[:,8].reshape(len(w),-1).astype(float)
h=np.c_[x,x-w[:,0].reshape(len(w),-1)]
Y=(w[:,9:]-w[:,8:9]).astype(float)
assert len(w)==3119 and len(set(zip(v,t)))==len(w)
def ridge(train,X):
 # Sufficient statistics for a small multi-output regression.
 mu=X[train].mean(0);sd=X[train].std(0)+1e-6
 z=(X[train]-mu)/sd
 y=Y[train].reshape(len(z),-1);center=y.mean(0)
 beta=np.linalg.solve(np.einsum('ni,nj->ij',z,z)+100*np.eye(z.shape[1]),z.T@(y-center))
 def predict(i):
  out=((X[i]-mu)/sd)@beta+center
  assert np.isfinite(out).all()
  return out.reshape(len(i),34,21,3)
 return predict
def score(e):return np.sqrt((e*e).sum(-1)).mean()
def select(diff,rng):
 order=np.argsort(-diff,kind='stable')
 return {'first':[np.arange(5)],'recent':[np.arange(len(diff)-5,len(diff))],
         'disagreement':[order[:5]],'random':[rng.choice(len(diff),5,replace=False) for _ in range(100)]}
rows=[];choices=[]
for n,g in enumerate(np.unique(v)):
 tr=v!=g
 A=np.flatnonzero((v==g)&(t>=100)&(t<140))
 B=[np.flatnonzero((v==g)&(t>=s)&(t<s+80)) for s in (140,360)]
 assert len(A)==40 and all(len(b)==80 and t[A].max()<t[b].min() for b in B)
 base=ridge(tr,h);alt=ridge(tr,x)
 diff=np.linalg.norm(base(A)-alt(A),axis=-1).mean((1,2))
 # Freeze all choices before revealing a single A response or examining any B input.
 plans=select(diff,np.random.default_rng(20261223+n))
 for method,sets in plans.items():
  for seed,ids in enumerate(sets):
   chosen=A[ids]
   assert len(np.unique(chosen))==5
   choices.append([g,method,seed,' '.join(map(str,t[chosen])),diff[ids].mean(),int((a[chosen]==1).sum())])
 for mode,predict in [('hidden',base),('conditional',ridge(tr,np.c_[h,a]))]:
  for label,b in zip(['same','next'],B):
   errors=Y[b]-predict(b);before=score(errors)
   for method,sets in plans.items():
    post=[]
    for ids in sets:
     chosen=A[ids]
     offset=(Y[chosen]-predict(chosen)).sum(0)/9
     post.append(score(errors-offset))
    rows.append([g,mode,label,method,before,np.mean(post),before-np.mean(post),np.std(post)])
df=pd.DataFrame(rows,columns='vp mode B method before after gain random_sd'.split())
df.to_csv(O/'acquisition.csv',index=False)
pd.DataFrame(choices,columns='vp method repeat trials disagreement left_count'.split()).to_csv(O/'selected.csv',index=False)
def report(k,diff):
 ci=np.percentile(np.random.default_rng(42).choice(diff,(10000,len(diff))).mean(1),[2.5,97.5])
 print(k,round(diff.mean(),4),ci,sum(diff>0))
for key,block in df.groupby(['mode','B']):
 print(key,block.groupby('method')[['before','after','gain']].mean())
 z=block.pivot(index='vp',columns='method',values='gain')
 for k in z:report(k,z[k].values)
 for k in ['random','recent','first']:report('disagreement minus '+k,(z.disagreement-z[k]).values)
