"""Recover unsaved joint-level diagnostics for exactly the three frozen ablations."""
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
threadpool_limits(1)
O=Path('lab/out')
z=np.load('data/pose_windows.npz')
v=z['vp'];W=z['window'].astype(float)
d=pd.read_csv('data/all_data.csv').set_index(['vp','trial'])
a=np.array([{'left':1,'right':-1}[d.at[key,'side_played']] for key in zip(v,z['trial'])])
H=W[:,:9:2].reshape(len(v),-1);T=W[:,9:]
parts={'all':np.arange(21),'axis':np.arange(5),'upper':np.arange(5,13),'lower':np.arange(13,21)}
periods={'all':slice(None),'early':slice(0,10),'mid':slice(10,20),'late':slice(20,None),'end':slice(-1,None)}
rows=[];gaps=[]
for g in sorted(set(v)):
 b=v==g
 for k,x in [('A',a[:,None]),('H',H),('HA',np.c_[H,a])]:
  mu=x[~b].mean(0);sd=x[~b].std(0)+1e-5
  model=Ridge(alpha=100).fit((x[~b]-mu)/sd,T[~b].reshape(sum(~b),-1))
  p=model.predict((x[b]-mu)/sd).reshape((-1,34,21,3))
  e=np.linalg.norm(p-T[b],axis=-1)
  if k=='HA':
   # Linear HA has constant action contrast within a fold.
   gap=np.linalg.norm((2*model.coef_[:,-1]/sd[-1]).reshape(34,21,3),axis=-1)
  for part,j in parts.items():
   for period,sl in periods.items():
    rows.append([g,k,part,period,e[:,sl][:,:,j].mean()])
    if k=='HA':gaps.append([g,part,period,gap[sl][:,j].mean()])
r=pd.DataFrame(rows,columns='vp model part period error'.split())
q=pd.DataFrame(gaps,columns='vp part period gap'.split())
base=pd.read_csv(O/'raw_folds.csv').set_index(['vp','model'])
for i in r[(r.part=='all')&(r.period=='all')].itertuples():
 assert abs(i.error-base.at[(i.vp,i.model),'MPJPE'])<.0001
r.to_csv(O/'parts.csv',index=False);q.to_csv(O/'contrast.csv',index=False)
print(r.pivot_table(index=['part','period'],columns='model',values='error').join(q.groupby(['part','period']).gap.mean()))
