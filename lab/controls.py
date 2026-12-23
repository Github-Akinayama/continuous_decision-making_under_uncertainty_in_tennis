"""Ask whether within-regime fluctuations help beyond estimating the block bias."""
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import roc_auc_score
threadpool_limits(1)
d=pd.read_csv('../data/all_data.csv').sort_values(['vp','trial'])
d=d[d.trial%220>=100].dropna(subset=['side_played']).reset_index(drop=True)
d['a']=d.side_played.map({'left':1,'right':-1})
d['s']=d.trial//220
d['j']=d.trial%220
d['p']=d.groupby(['vp','s']).a.transform(lambda a:a.shift().rolling(20,min_periods=1).mean()).fillna(0)
# Freeze past-only estimate after the first biased block, discard all earlier trials from fitting and scoring.
d['frozen']=d.p.where(d.j==160).groupby([d.vp,d.s]).ffill()
d=d[d.j>=160].copy()
assert np.allclose(abs(d.frozen),.6)
a=d.a.values;v=d.vp.values;y=d.hit_true_false.values
f=d.frozen.values;m=d.p.values
H=d.filter(like='side_tendency').values[:,:41:4]*100
F=d.filter(like='side_tendency').values[:,41:]*100
rows=[]
for name,x in [('none',a*0),('rolling',m),('frozen',f),('both',np.c_[f,m])]:
 for g in np.unique(v):
  b=v==g
  def standard(z):return (z-z[~b].mean(0))/(z[~b].std(0)+1e-7)
  z=standard(np.c_[H,a,x])
  p=Ridge(alpha=30).fit(z[~b],F[~b]).predict(z[b])
  q=standard(x.reshape(len(x),-1)*a[:,None])
  prob=LogisticRegression(C=.1).fit(q[~b],y[~b]).predict_proba(q[b])[:,1]
  rows.append([name,g,abs(p-F[b]).mean(),roc_auc_score(y[b],prob),((prob-y[b])**2).mean()])
frame=pd.DataFrame(rows,columns='context vp MAE AUC Brier'.split())
frame.to_csv('out/regime.csv',index=False)
print(len(d),frame.groupby('context').mean(numeric_only=True))
for col in ['MAE','Brier']:
 z=frame.pivot(index='vp',columns='context',values=col)
 diff=(z.frozen-z.both).values
 print(col,diff.mean(),np.percentile(np.random.default_rng(42).choice(diff,(10000,len(diff))).mean(1),[2.5,97.5]))
