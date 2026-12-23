"""Action-aware traditional baselines. Reuse all v1 splits, targets and scoring."""
from common_v1 import *
def baseline(tr,kind):
    h,u,y=tr
    if kind=='add':return fit(tr,True)
    if kind!='interaction':raise ValueError(kind)
    mu=h.mean(0)
    def expand(x,a):
        z=(x-mu)*a[:,:,None,None]
        return np.concatenate([z,x],axis=1) # retain true last pose as displacement origin
    f=fit((expand(h,u),u,y),True)
    return lambda x,a:f(expand(x,a),a)
if __name__=='__main__':
    rows=[]
    for player,tr,k,blocks in folds():
        for kind in ['add','interaction']:
            f=baseline(tr,kind)
            adj=.5*(k[2]-f(*k[:2])).mean(0)
            for block,(h,u,y) in blocks.items():
                p=f(h,u)
                rows.append([player,block,kind,score(p,y),score(p+adj,y)])
    d=pd.DataFrame(rows,columns='player block method raw cal'.split())
    wide=d.pivot(index=['player','block'],columns='method')
    ref=pd.read_csv(root/'reference_v1.csv').set_index(['player','block']).sort_index()
    for col,old in [('raw','HA'),('cal','HA_cal')]:
        assert np.allclose(wide[col,'add'],ref[old],rtol=0,atol=1e-8)
    d.to_csv(root/'p0_v2.csv',index=False)
    print(d.groupby(['block','method'])[['raw','cal']].mean())
    print(pd.read_csv(root/'p2_v1.csv').groupby(['block','method']).mpjpe.mean())
