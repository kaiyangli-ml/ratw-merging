import json,os
from pathlib import Path
FB=BL=Path(__file__).resolve().parent

def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'))
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp'+str(os.getpid()));t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
