"""Fixed recording frame test. No use of record length to place input or target."""
import numpy as np,pandas as pd,struct,json,sys
from pathlib import Path
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
threadpool_limits(1)
root=Path('c3d_files')
if '--extract' in sys.argv:
 import py7zr,hashlib
 h=hashlib.md5()
 with open('full.7z','rb') as f:
  while b:=f.read(2**20):h.update(b)
 assert h.hexdigest()=='0dc9b7fda09d4bb9704c1cc9f5958b66'
 with py7zr.SevenZipFile('full.7z') as z:
  names=[x for x in z.getnames() if x.endswith('.c3d')]
  assert len(names)==6160
  z.extract(targets=names)
def read(f):
 with open(f,'rb') as fp:
  h=fp.read(512)
  npt,analog,first,last=struct.unpack_from('<4H',h,2)
  scale,start,_,rate=struct.unpack_from('<fHHf',h,12)
  assert npt==21 and not analog and scale<0 and first==1
  fp.seek((start-1)*512)
  return np.fromfile(fp,'<f4',count=last*84).reshape(-1,21,4)[:,:,:3],rate
d=pd.read_csv('data/all_data.csv').sort_values(['vp','trial'])
d=d[d.trial%220>=100].dropna(subset=['side_played'])
d['A']=d.side_played.map({'left':1,'right':-1})
d['mem']=d.groupby(['vp',d.trial//220]).A.transform(lambda a:a.shift().rolling(20,min_periods=1).mean()).fillna(0)
d=d.set_index(['vp','trial'])
O=Path('lab/out');O.mkdir(exist_ok=True,parents=True)
cache=Path('data/pose_windows.npz')
if '--cached' in sys.argv:
 pack=np.load(cache,allow_pickle=False)
 keys=list(zip(pack['vp'],pack['trial']))
 data=pack['window']
else:
 audit=[];data=[];keys=[]
 for f in sorted(root.glob('*/*.c3d')):
  g=f.parent.name;t=int(f.stem.split('_')[-1])
  if (g,t) not in d.index:continue
  a,hz=read(f)
  if len(a)<941:
   audit.append([g,t,len(a),hz,'short',None,None]);continue
  w=a[520:941:10]
  if not np.isfinite(w).all() or (w==0).all(-1).any():
   audit.append([g,t,len(a),hz,'missing',None,None]);continue
  # Diagnostic only. Never feed best lag or target-derived errors to predictor.
  y=d.loc[(g,t)].filter(like='side_tendency').values.astype(float)*100
  x=a[:,15,0]+a[:,19,0]-2*a[:,0,0]
  u=np.lib.stride_tricks.sliding_window_view(x,241)[400:900]
  err=np.abs(u-y).mean(1)
  audit.append([g,t,len(a),hz,'ok',int(err.argmin()+440),err.min()])
  keys.append((g,t));data.append(w-w[8,0])
 O=Path('lab/out');O.mkdir(exist_ok=True,parents=True)
 audit=pd.DataFrame(audit,columns='vp trial frames rate status lag err'.split())
 audit.to_csv(O/'alignment.csv',index=False)
 print(audit.status.value_counts(),audit.groupby('vp')[['frames','lag','err']].median(),audit.lag.describe(),(audit.rate==audit.frames).mean())
 np.savez_compressed(cache,vp=[a for a,b in keys],trial=[b for a,b in keys],window=np.array(data))
D=d.loc[keys];G=D.index.get_level_values(0).values
assert D.index.is_unique
W=np.array(data,dtype=float);A=D.A.values;M=D.mem.values
H=W[:,:9:2].reshape(len(W),-1);T=W[:,9:]
print(W.shape,np.percentile(abs(W),[95,99,100]))
if len(set(G))<2:sys.exit()
rows=[];demo=[];adapt=[];spatial=[]
# Hypothesized adjacency from point order, not anatomical ground truth.
edges=np.array([(0,1),(1,2),(2,3),(3,4),(3,5),(5,6),(6,7),(7,8),(3,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)])
def decompose(g,k,p,y):
 delta=p-y
 shift=delta.mean(2,keepdims=True)
 for phase,sl in [('all',slice(None)),('early',slice(0,10)),('late',slice(20,None))]:
  def err(z):return np.linalg.norm(z[:,sl],axis=-1).mean()
  spatial.append([g,k,phase,err(shift),err(delta-shift),err(delta[:,:,edges[:,0]]-delta[:,:,edges[:,1]])])
for g in sorted(set(G)):
 b=G==g
 def fit(x):
  mu=x[~b].mean(0);sd=x[~b].std(0)+1e-5
  z=(x-mu)/sd
  model=Ridge(alpha=100).fit(z[~b],T[~b].reshape(sum(~b),-1))
  return lambda q:model.predict((q-mu)/sd).reshape((-1,34,21,3))
 for k,x in [('hold',None),('A',A[:,None]),('pose',H[:,-63:]),('H',H),('poseA',np.c_[H[:,-63:],A]),('HA',np.c_[H,A]),('HAM',np.c_[H,A,M])]:
  if x is None:p=W[b,8:9]
  else:
   model=fit(x);p=model(x[b])
  assert np.isfinite(p).all()
  decompose(g,k,p,T[b])
  e=np.linalg.norm(p-T[b],axis=-1)
  rows.append([g,k,len(e),e.mean(),e[:,:10].mean(),e[:,20:].mean(),e[:,-1].mean()])
 # p is the held-out HAM prediction. The file order is lexical, so use trial numbers.
 trial=D.index.get_level_values(1).values[b]
 for k in [0,5,20,40]:
  for split in ['pooled','side']:
   adj=p.copy()
   for a in ([1,-1] if split=='side' else [0]):
    subset=A[b]==a if a else np.ones(len(trial),bool)
    support=subset&(trial<100+k)
    adj[subset]+=(T[b][support]-p[support]).sum(0)/(4+support.sum())
   if k==20 or (k==0 and split=='side'):
    q=trial>=140
    decompose(g,str(k)+split,adj[q],T[b][q])
   err=np.linalg.norm(adj-T[b],axis=-1).mean((1,2))
   adapt.append([g,k,split,err[trial>=140].mean(),err[trial>=320].mean()])
 # Show the first available held-out trial for each action in chronological order
 for a in [-1,1]:
  ids=np.flatnonzero(b&(A==a));i=ids[np.argmin(D.index.get_level_values(1).values[ids])]
  pair=[model(np.c_[H[i:i+1],np.array([j]),M[i:i+1]])[0].round(1).tolist() for j in [1,-1]]
  demo.append([g,int(keys[i][1]),a,W[i].round(1).tolist(),*pair])
sp=pd.DataFrame(spatial,columns=['vp','model','period','centroid','centered','edge'])
sp.to_csv(O/'spatial.csv',index=False)
print(sp.groupby(['model','period'])[['centroid','centered','edge']].mean())
cal=pd.DataFrame(adapt,columns=['vp','K','method','fixed','second'])
cal.to_csv(O/'raw_calibration.csv',index=False)
print(cal.groupby(['K','method'])[['fixed','second']].mean())
for col in ['fixed','second']:
 zcal=cal.pivot(index='vp',columns=['K','method'],values=col)
 for ref in [(0,'side'),(20,'pooled')]:
  diff=(zcal[ref]-zcal[(20,'side')]).values
  print(col,ref,diff.mean(),np.percentile(np.random.default_rng(42).choice(diff,(10000,len(diff))).mean(1),[2.5,97.5]),sum(diff>0))
df=pd.DataFrame(rows,columns='vp model n MPJPE early late end'.split())
df.to_csv(O/'raw_folds.csv',index=False)
z=df.groupby('model').mean(numeric_only=True).round(3)
print(z)
wide=df.pivot(index='vp',columns='model',values='MPJPE')
for k,j in [('pose','H'),('poseA','HA'),('hold','HAM'),('H','HA'),('HA','HAM')]:
 diff=(wide[k]-wide[j]).values
 print(k,j,np.mean(diff),np.percentile(np.random.default_rng(42).choice(diff,(10000,len(diff))).mean(1),[2.5,97.5]),sum(diff>0))
json.dump(dict(n=len(W),players=len(set(G)),results=z.to_dict('index'),demo=demo),open(O/'raw.json','w'),allow_nan=False)
