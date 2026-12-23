from pathlib import Path
import json,csv
O=Path('out')
tpl=Path('template.html').read_text()
raw=(O/'raw.json').read_text() if (O/'raw.json').exists() else 'null'
data=json.loads((O/'results.json').read_text())
data['folds']={}
for row in csv.DictReader(open(O/'folds.csv')):
 data['folds'].setdefault(row['vp'],{})[row['model']]=round(float(row['MAE']),3)
if (O/'raw_calibration.csv').exists():
 data['calibration']=list(csv.DictReader(open(O/'raw_calibration.csv')))
if (O/'spatial.csv').exists():
 data['spatial']=list(csv.DictReader(open(O/'spatial.csv')))
if (O/'acquisition.csv').exists():
 data['acq']=list(csv.DictReader(open(O/'acquisition.csv')))
if (O/'parts.csv').exists():
 data['parts']=list(csv.DictReader(open(O/'parts.csv')))
 data['contrast']=list(csv.DictReader(open(O/'contrast.csv')))
for k in ['p1_v1','p1_detail','reference_v1','p0_v2','p1_v2','p2_v2']:
 path=Path(k+'.csv')
 if not path.exists():path=O/path
 if not path.exists():path=Path('benchmark')/(k+'.csv')
 if path.exists():data[k]=list(csv.DictReader(open(path)))
html=tpl.replace('/*DATA*/',json.dumps(data,allow_nan=False)).replace('/*POSE*/',raw)
if raw=='null' or json.loads(raw)['players']<13:html=html.replace('<title>', '<meta http-equiv="refresh" content="180"><title>')
(O/'index.tmp').write_text(html)
(O/'index.tmp').replace(O/'index.html')
