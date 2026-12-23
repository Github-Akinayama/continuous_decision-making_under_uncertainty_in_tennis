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
 import time
 for attempt in range(10):
  size=p.stat().st_size if p.exists() else 0
  if size==end-i:break
  with p.open('ab') as f:
   rc=subprocess.run(['curl','-fsSL','--speed-time','45','--speed-limit','1000','--max-time','600','-r',f'{i+size}-{end-1}','https://zenodo.org/records/18683813/files/c3d_files.7z'],stdout=f).returncode
  if rc:time.sleep(5*(attempt+1))
 assert p.stat().st_size==end-i
 print(i,flush=True)
 return p
with ThreadPoolExecutor(6) as pool,open('full.7z','wb') as out:
 h=hashlib.md5()
 for p in pool.map(get,range(0,n,step)):
  b=p.read_bytes();out.write(b);h.update(b)
print(h.hexdigest())
assert h.hexdigest()=='0dc9b7fda09d4bb9704c1cc9f5958b66'
