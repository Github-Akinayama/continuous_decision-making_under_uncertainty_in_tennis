from pathlib import Path
import json
O=Path('out')
tpl=Path('template.html').read_text()
raw=(O/'raw.json').read_text() if (O/'raw.json').exists() else 'null'
html=tpl.replace('/*DATA*/',(O/'results.json').read_text()).replace('/*POSE*/',raw)
if raw=='null' or json.loads(raw)['players']<13:html=html.replace('<title>', '<meta http-equiv="refresh" content="180"><title>')
(O/'index.tmp').write_text(html)
(O/'index.tmp').replace(O/'index.html')
