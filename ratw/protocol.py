"""Pure protocol functions, importable without CUDA or model dependencies."""
import hashlib,json,math,os
from pathlib import Path
GAMMAS=[0,.25,.5,1,2,3]
METHODS=['regmean','lot','fisher','regmean_plusplus','doge','wudi','task_arithmetic','ties_merging','tsv_m','iso_cts','ace_merging']
NAMES=dict(zip(METHODS,['RegMean','LOT','Fisher','RegMean++','DOGE','WUDI','TA','TIES','TSV-M','Iso-CTS','ACE-Merging']))
EXPECTED_L14={'hidden_size':1024,'num_hidden_layers':24,'patch_size':14,'image_size':224,'projection_dim':768}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp'+str(os.getpid()));t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'))
def choose(rows):
 assert rows;assert all(math.isfinite(r['val_mean']) for r in rows)
 return min(rows,key=lambda r:(-r['val_mean'],r['gamma'],canonical(r['params'])))
def metrics(report,tasks,expert):
 acc={t:100*float(report[t]['accuracy']) for t in tasks};assert all(math.isfinite(v) and 0<=v<=100 for v in acc.values())
 assert all(0<expert[t]<=100 for t in tasks)
 retention={t:100*acc[t]/expert[t] for t in tasks};tail=sorted(tasks,key=lambda t:(retention[t],t))[:math.ceil(.2*len(tasks))]
 return {'acc':sum(acc.values())/len(acc),'tail20':sum(retention[t] for t in tail)/len(tail),'tail_tasks':tail,'retention':retention}
def architecture(raw):
 v=raw.get('vision_config',raw);return {k:v[k] for k in ['hidden_size','num_hidden_layers','patch_size','image_size']}|({'projection_dim':raw['projection_dim']} if 'projection_dim' in raw else {})
def check_l14(raw,full=False):
 actual=architecture(raw)
 for k,v in EXPECTED_L14.items():
  if k=='projection_dim' and not full:continue
  assert actual.get(k)==v,('Not the required CLIP ViT-L/14 (224) architecture',k,actual.get(k),v)
 return actual
