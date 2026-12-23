"""Leave one player out, one forecast per return. Run in lab/."""
import numpy as np, pandas as pd, json,hashlib
from pathlib import Path
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
threadpool_limits(1)
out=Path('out');out.mkdir(exist_ok=True)
path=Path('../data/all_data.csv')
assert hashlib.sha256(path.read_bytes()).hexdigest()=='c611435ce54525d64d5c9238f89f9a586249e807c91ad5056bd6e2efa771588a'
d=pd.read_csv(path).sort_values(['vp','trial'])
assert not d.duplicated(['vp','trial']).any()
d=d[d.trial%220>=100].dropna(subset=['side_played']).reset_index(drop=True)
v=d.vp.values
A=d.side_played.map({'left':1,'right':-1}).values
t=d.trial.values
S=t//220
Y=d.iloc[:,12:].values*100
assert Y.shape==(3359,241) and np.isfinite(Y).all()
hit=d.hit_true_false.values
correct=d.correct_response.replace({'TRUE':'1','FALSE':'0'}).astype(int).values
groups=np.unique(v)
def memory(k):
 return pd.Series(A).groupby([v,S]).transform(lambda x:x.shift().rolling(k,min_periods=1).mean()).fillna(0).values
m1,m5,m20=[memory(i) for i in (1,5,20)]
H=Y[:,:41:4]
F=Y[:,41:]
def fit(x,y,tr,te,cls=False):
 x=np.asarray(x).reshape(len(y),-1)
 z=(x-x[tr].mean(0))/(x[tr].std(0)+1e-7)
 if cls:return LogisticRegression(C=.1,max_iter=500).fit(z[tr],y[tr]).predict_proba(z[te])[:,1]
 return Ridge(alpha=30).fit(z[tr],y[tr]).predict(z[te])
def cv(x,y,cls=False):
 p=np.empty_like(y,dtype=float)
 for g in groups:p[v==g]=fit(x,y,v!=g,v==g,cls)
 return p
def features(a):
 return np.c_[H,a,H*a[:,None],m1,m5,m20,a*m5,a*m20]
X=features(A)
models={'mean':A*0,'last':H[:,-1],'H':H,'A':A,'HA':np.c_[H,A],'HAx':np.c_[H,A,H*A[:,None]],'HA1':np.c_[H,A,m1],'HA5':np.c_[H,A,m5],'HA20':np.c_[H,A,m20],'HAM':np.c_[H,A,m1,m5,m20],'full':X,'earlyA':np.c_[H[:,:6],A]}
# Explicit design and recency controls
models.update(freq=np.c_[A,m20,A*m20],memoryOnly=m20,early=H[:,:6],lag1=A*m1,lag5=A*m5,lag20=A*m20,
              phase=np.c_[H,A,t%220,(t%220>=140),S],phase20=np.c_[H,A,t%220,(t%220>=140),S,m20])
pred={k:cv(x,F) for k,x in models.items()}
pred['hold']=np.repeat(H[:,[-1]],200,axis=1)
pred['velocity']=H[:,[-1]]+(H[:,[-1]]-H[:,[-6]])*np.arange(1,201)/20
rows=[]
def score(k,p,mask):
 for g in groups:
  ix=(v==g)&mask
  e=np.abs(F[ix]-p[ix])
  rows.append([k,g,len(e),e.mean(),e[:,:40].mean(),e[:,40:100].mean(),e[:,100:].mean(),e[:,-1].mean(),np.mean(e**2)**.5])
for k,p in pred.items():score(k,p,t>=0)
def choices(a):
 xa=features(np.full(len(A),a));p=np.empty_like(F);q=np.empty(len(A))
 for g in groups:
  b=v==g
  x=np.where(b[:,None],xa,X)
  p[b]=fit(x,F,~b,b);q[b]=fit(x,hit,~b,b,True)
 return p,q
L,l=choices(1);R,r=choices(-1)
assert np.allclose(np.where(A[:,None]==1,L,R),pred['full'])
score('opposite',np.where(A[:,None]==1,R,L),t>=0)
for k in [0,1,5,10,20,40]:
 p=pred['full'].copy()
 for g in groups:
  for a in [1,-1]:
   ix=(v==g)&(A==a)
   support=ix&(t<100+k)
   p[ix]+=(F[support]-p[support]).sum(0)/(4+support.sum())
 score('K'+str(k),p,t>=140)
 score('transfer'+str(k),p,S==1)
df=pd.DataFrame(rows,columns='model vp n MAE first200 mid late end RMSE'.split())
df.to_csv(out/'folds.csv',index=False)
def summary(df):
 z=df.groupby('model').mean(numeric_only=True).round(4);print(z.to_string());return z.to_dict('index')
res={'motion':summary(df)}
def compare(frame,col,pairs):
 a=frame.pivot(index='vp',columns='model',values=col)
 for i,j in pairs:
  diff=(a[i]-a[j]).values
  ci=np.percentile(np.random.default_rng(42).choice(diff,(10000,len(diff))).mean(1),[2.5,97.5])
  print(col,i,j,round(diff.mean(),5),ci,(diff>0).sum())
compare(df,'MAE',[('mean','H'),('last','H'),('A','HA'),('H','HA'),('HA','HAM'),('phase','phase20'),('HA5','HA20'),('early','earlyA'),('K0','K20'),('transfer0','transfer20')])
compare(df,'first200',[('last','H'),('A','HA'),('H','HA')])
compare(df,'late',[('A','HA'),('H','HA'),('HA','HAM')])
for name,y in [('hit',hit),('correct',correct)]:
 rows=[]
 for k in ['mean','H','A','HA','HAx','full','freq','lag1','lag5','lag20' ]:
  p=cv(models[k],y,True)
  for g in groups:
   b=v==g
   rows.append([k,g,roc_auc_score(y[b],p[b]),np.mean((p[b]-y[b])**2)])
 frame=pd.DataFrame(rows,columns=['model','vp','AUC','Brier'])
 frame.to_csv(out/(name+'.csv'),index=False);res[name]=summary(frame)
 compare(frame,'Brier',[('mean','full'),('HAx','full'),('freq','full')])
# Lateral onset as recorded. Report raw and a time-bounded sensitivity analysis.
rt=d.lateral_movement_initiation.values*1000
rtrows=[]
for k in ['mean','H','A','HA','full','freq']:
 for bounded in [0,1]:
  mask=(rt>=0)&(rt<=1000) if bounded else np.isfinite(rt)
  for g in groups:
   b=(v==g)&mask
   p=fit(models[k],rt,(v!=g)&mask,b)
   rtrows.append([k+('_bounded' if bounded else ''),g,b.sum(),np.abs(rt[b]-p).mean()])
frame=pd.DataFrame(rtrows,columns=['model','vp','n','ms'])
frame.to_csv(out/'onset.csv',index=False);res['onset']=summary(frame)
print(frame.groupby('model').n.sum())
# Observed past only, no labels from the future
d['past20']=m20
d['group']=np.select([t%220<140,A*m20>0,A*m20<0],['neutral','aligned','against'],'tie')
d['correct']=correct
stats=d.groupby('group').agg(n=('vp','size'),hit=('hit_true_false','mean'),direction=('correct','mean'))
print(stats);res['stats']=stats.to_dict('index')
d[['vp','trial','side_played','past20','group','hit_true_false','correct']].to_csv(out/'trials.csv',index=False)
res['demo']=[]
for g in groups:
 for s in (0,1):
  for a in (1,-1):
   for phase in (0,1):
    ix=np.where((v==g)&(S==s)&(A==a)&((t%220>=180)==phase))[0]
    i=ix[0]
    res['demo'].append([g,int(t[i]),int(a),int(hit[i]),m20[i],round(l[i],4),round(r[i],4),Y[i,::2].round(2).tolist(),L[i,1::2].round(2).tolist(),R[i,1::2].round(2).tolist(),pred['H'][i,1::2].round(2).tolist()])
res['separation']=np.abs(L-R).mean(0)[[19,39,99,199]].round(2).tolist()
print('separation',res['separation'])
json.dump(res,open(out/'results.json','w'),allow_nan=False)
