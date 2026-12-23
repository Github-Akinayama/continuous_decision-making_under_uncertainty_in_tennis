from common_v1 import folds,fit,score,root
import numpy as np,pandas as pd
rng=np.random.default_rng(20261223)
rows=[];details=[];perms=[]
parts={'all':slice(None),'axis':slice(0,5),'upper':slice(5,13),'lower':slice(13,21)}
times={'all':slice(None),'early':slice(10),'mid':slice(10,20),'late':slice(20,None),'end':slice(-1,None)}
for player,tr,k,blocks in folds():
 f=fit(tr,False);g=fit(tr,True)
 assert len(tr[0])==1440
 for block,(h,a,y) in blocks.items():
  p=f(h,a);q=g(h,a);rev=g(h,-a)
  # Only direction, no current pose. Unregularized per-side train mean.
  u=np.stack([tr[2][tr[1][:,0]==j].mean(0) for j in a[:,0]])
  counts=np.unique(a,return_counts=True)[1]
  assert sorted(counts)==[16,64]
  # Permute U within player and B (same 80/20 frequency). Binary U gives exact lookup.
  ok=np.linalg.norm(q-y,axis=-1).mean((1,2));bad=np.linalg.norm(rev-y,axis=-1).mean((1,2))
  masks=np.stack([rng.permutation(a[:,0])==a[:,0] for i in range(1000)])
  shuffled=np.where(masks,ok,bad).mean(1)
  exact=np.where(a[:,0]==1,(a==1).mean(),(a==-1).mean())
  loss=(exact*ok+(1-exact)*bad).mean()
  perms.append([player,block,loss,shuffled.mean(),shuffled.std(),(1-exact).mean()])
  for name,val in [('H',score(p,y)),('HA',score(q,y)),('U_only',score(u,y)),('shuffle',loss),('reverse',score(rev,y))]:
   rows.append([player,block,name,val])
  for part,j in parts.items():
   for time,t in times.items():
    def metrics(pred):
     e=(pred-y)[:,t]
     return [np.linalg.norm(z[:,:,j],axis=-1).mean() for z in [e,e-e.mean(2,keepdims=True)]]
    details.append([player,block,part,time,*metrics(p),*metrics(q),score(q[:,t,j],rev[:,t,j])])
df=pd.DataFrame(rows,columns='player block method mpjpe'.split())
wide=df.pivot(index=['player','block'],columns='method',values='mpjpe')
ref=pd.read_csv(root/'reference_v1.csv').set_index(['player','block']).loc[wide.index]
err=(wide[['H','HA']]-ref[['H','HA']]).abs().max().max()
print('max reference difference',err);assert err<1e-9
df.to_csv(root/'p1_v1.csv',index=False)
pd.DataFrame(perms,columns='player block expected simulation sd changed'.split()).to_csv(root/'p1_permutation.csv',index=False)
ds=pd.DataFrame(details,columns='player block part horizon H H_centered HA HA_centered gap'.split())
ds['gain']=ds.H-ds.HA;ds['relative_gain']=ds.H_centered-ds.HA_centered
ds.to_csv(root/'p1_detail.csv',index=False)
print(wide.groupby('block').mean().round(4))
def gain(tag,x):
 print(tag,round(x.mean(),4),np.percentile(np.random.default_rng(42).choice(x,(10000,len(x))).mean(1),[2.5,97.5]).round(4),sum(x>0))
for b in ['same','next']:
 z=wide.xs(b,level=1)
 for m in ['H','shuffle','U_only']:gain(b+' '+m+' - HA',z[m]-z.HA)
 for t in ['all','early','mid','late']:
  q=ds[(ds.block==b)&(ds.part=='all')&(ds.horizon==t)]
  gain(b+' '+t,q.gain);gain(b+' centered '+t,q.relative_gain)
print(ds[(ds.part=='all')|(ds.horizon=='late')].groupby(['block','part','horizon']).mean(numeric_only=True).round(3).to_string())
