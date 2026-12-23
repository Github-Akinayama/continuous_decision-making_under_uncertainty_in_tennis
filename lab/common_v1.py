"""Shared offline benchmark. Run with ../env/bin/python common_v1.py."""
from pathlib import Path
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
threadpool_limits(1)
root=Path(__file__).resolve().parent
def folds():
    z=np.load(root.parent/'data/pose_windows.npz')
    ix=np.lexsort((z['trial'],z['vp']))
    v,t,w=[z[k][ix] for k in ('vp','trial','window')]
    assert w.shape==(3119,43,21,3) and len(set(v))==13 and len(set(zip(v,t)))==len(v)
    d=pd.read_csv(root.parent/'data/all_data.csv').set_index(['vp','trial'])
    a=np.array([{'left':1.,'right':-1.}[d.at[key,'side_played']] for key in zip(v,t)])[:,None]
    h=w[:,:9:2].astype(float); y=w[:,9:].astype(float)
    assert np.isfinite(w).all() and (h[:,-1,0]==0).all()
    def batch(i):return (h[i],a[i],y[i])
    for p in sorted(set(v)):
        def block(lo,n):
            i=np.where((v==p)&(t>=lo)&(t<lo+n))[0]
            assert np.array_equal(t[i],np.arange(lo,lo+n))
            return batch(i)
        yield p,batch((v!=p)&(t>=100)&(t<220)),block(100,5),{'same':block(140,80),'next':block(360,80)}
def fit(train,action=True):
    def features(h,a):
        x=h.reshape(len(h),-1)
        return np.c_[x,a] if action else x
    h,a,y=train
    x=features(h,a); mu=x.mean(0); sd=x.std(0)+1e-6
    z=(x-mu)/sd; target=(y-h[:,[-1]]).reshape(len(h),-1); b=target.mean(0)
    beta=np.linalg.solve(np.einsum('ni,nj->ij',z,z)+100*np.eye(z.shape[1]),np.einsum('ni,nj->ij',z,target-b))
    def predict(h,a):
        return h[:,[-1]]+(np.einsum('ni,ij->nj',(features(h,a)-mu)/sd,beta)+b).reshape(-1,34,21,3)
    return predict
def score(pred,y):
    assert pred.shape==y.shape and np.isfinite(pred).all()
    return np.linalg.norm(pred-y,axis=-1).mean()
if __name__=='__main__':
    rows=[]
    for player,tr,k,blocks in folds():
        f=fit(tr,False); g=fit(tr)
        offset=.5*(k[2]-g(*k[:2])).mean(0)
        for block,(h,a,y) in blocks.items():
            p=f(h,a); q=g(h,a)
            assert np.array_equal(p,f(h,-a))
            rows.append([player,block,score(np.repeat(h[:,[-1]],34,1),y),score(p,y),score(q,y),score(q+offset,y)])
    df=pd.DataFrame(rows,columns='player block hold H HA HA_cal'.split())
    df.to_csv(root/'reference_v1.csv',index=False)
    print(df.groupby('block').mean(numeric_only=True))
