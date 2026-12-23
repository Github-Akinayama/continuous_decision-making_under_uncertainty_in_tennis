from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,hashlib,os
root=Path('chunks')
root.mkdir(exist_ok=True)
n=1764353937
step=25000000
def get(i):
 p=root/str(i)
 end=min(n,i+step)
 if not p.exists() or p.stat().st_size!=end-i:
  subprocess.run(['curl','-fsSL','--retry','4','--max-time','300','-r',f'{i}-{end-1}','https://zenodo.org/records/18683813/files/c3d_files.7z','-o',str(p)],check=True)
 assert p.stat().st_size==end-i
 print(i,flush=True)
 return p
with ThreadPoolExecutor(6) as pool,open('full.7z','wb') as out:
 h=hashlib.md5()
 for p in pool.map(get,range(0,n,step)):
  b=p.read_bytes();out.write(b);h.update(b)
print(h.hexdigest())
assert h.hexdigest()=='0dc9b7fda09d4bb9704c1cc9f5958b66'
