from p1_model_v2 import fit,fit_p1,fit_direct,project,lengths
from common_v1 import folds,score,root
import numpy as np,pandas as pd
def evaluate():
 rows=[];diag=[]
 for player,tr,k,blocks in folds():
  model=fit(tr)
  for name,f in [('DirectNL',model.direct),('P1',model)]:
   offset=.5*(k[2]-f(*k[:2])).mean(0)
   for block,(h,u,y) in blocks.items():
    q=f(h,u)
    for method,p in [(name,q),(name+'_cal',q+offset)]:
     rows.append([player,block,method,score(p,y)])
     e=p-y
     diag.append([player,block,method,score(p[:,:10],y[:,:10]),score(p[:,20:],y[:,20:]),
                  np.linalg.norm(e-e.mean(2,keepdims=True),axis=-1).mean(),
                  abs(lengths(p)-lengths(y)).mean(),abs(lengths(p)-lengths(h[:,[-1]])).mean()])
 df=pd.DataFrame(rows,columns='player block method mpjpe'.split())
 ds=pd.DataFrame(diag,columns='player block method early late centered length reference_length'.split())
 df.to_csv(root/'p1_v2.csv',index=False)
 ds.to_csv(root/'p1_v2_spatial.csv',index=False)
 z=df.pivot(index=['player','block'],columns='method',values='mpjpe')
 b=pd.read_csv(root/'p0_v2.csv').pivot(index=['player','block'],columns='method',values=['raw','cal'])
 for k in ['add','interaction']:
  z[k]=b['raw',k];z[k+'_cal']=b['cal',k]
 print(z.groupby('block').mean().round(5).to_string())
 print(ds.groupby(['block','method']).mean(numeric_only=True).round(5).to_string())
 for block in ['same','next']:
  x=z.xs(block,level=1)
  for k in ['DirectNL','add','interaction']:
   for suffix in ['','_cal']:
    d=(x[k+suffix]-x['P1'+suffix]).values
    ci=np.percentile(np.random.default_rng(42).choice(d,(10000,len(d))).mean(1),[2.5,97.5])
    print(block,k+suffix,'minus P1'+suffix,round(d.mean(),6),ci.round(6),sum(d>0))
if __name__=='__main__':evaluate()
