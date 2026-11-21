#!/usr/bin/env python3
"""Portable Native-first full-grid RW experiments for CLIP ViT-L/14 (224)."""
import argparse,csv,fcntl,gc,hashlib,json,os,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
from protocol import GAMMAS,METHODS,NAMES,canonical,choose,check_l14,metrics,sha,write

def config(path):
 path=Path(path).resolve();c=json.loads(path.read_text());c['_config_path']=str(path)
 defaults={'backbone':'vit_l14','clip_model':'openai/clip-vit-large-patch14','task_counts':[8,14,20,50,100],'methods':METHODS,'seed':0,'validation_batch_size':128,'test_batch_size':64,'preprocess_batch_size':64,'loader_workers':2,'cpu_threads':4,'gpu_cache_gib':0,'experts_map':None,'expert_checkpoint_pattern':'{data_task}/vision_model','splits_root':str(ROOT.parent/'datasets'),'expert_test_file':None}
 for k,v in defaults.items():c.setdefault(k,v)
 clip=os.path.expandvars(c['clip_model']);local=Path(clip).expanduser()
 if local.is_absolute() or clip.startswith('.') or (path.parent/local).exists():c['clip_model']=str(local if local.is_absolute() else path.parent/local)
 assert c['backbone']=='vit_l14';assert c['seed']==0
 assert all(n in [8,14,20,50,100] for n in c['task_counts']);assert all(m in METHODS for m in c['methods'])
 for k in ['output_root','dataset_root','expert_checkpoint_root','splits_root','experts_map','expert_test_file']:
  if c.get(k) is not None:
   p=Path(os.path.expandvars(c[k])).expanduser();assert '$' not in str(p),('unresolved environment variable',k)
   c[k]=str(p if p.is_absolute() else path.parent/p)
 if c['expert_test_file'] is None:c['expert_test_file']=str(Path(c['output_root'])/'expert_test.json')
 assert c['validation_batch_size']>0 and c['test_batch_size']>0
 return c

def assets(c):
 sets=json.loads((ROOT/'configs/tasksets.json').read_text());aliases=json.loads((ROOT/'configs/task_aliases.json').read_text());tasks=list(dict.fromkeys(t for n in c['task_counts'] for t in sets[str(n)]))
 supplied=json.loads(Path(c['experts_map']).read_text()) if c['experts_map'] else {}
 mapping={t:supplied.get(t,str(Path(c['expert_checkpoint_root'])/c['expert_checkpoint_pattern'].format(task=t,data_task=aliases.get(t,t)))) for t in tasks}
 return sets,aliases,tasks,mapping

def init(c):
 sets,aliases,tasks,mapping=assets(c);out=Path(c['output_root']);folder=out/'_configs'
 for n in c['task_counts']:
  ts=sets[str(n)]
  model={'_target_':'fusion_bench.modelpool.CLIPVisionModelPool','_recursive_':False,'processor':c['clip_model'],'platform':'hf','models':{'_pretrained_':c['clip_model'],**{t:mapping[t] for t in ts}},'train_datasets':{t:{'_target_':'ds100_fb.Ds100Split','task':t,'split':'train'} for t in ts}}
  write(folder/'modelpool'/f'ds100c_{n}_test.yaml',model)
  for split,suffix in [('test',''),('val','_valsub')]:
   taskpool={'_target_':'fusion_bench.taskpool.CLIPVisionModelTaskPool','_recursive_':False,'test_datasets':{t:{'_target_':'ds100_fb.Ds100Split','task':t,'split':split,**({'max_items':1000,'seed':0} if split=='val' else {})} for t in ts},'base_model':c['clip_model'],'clip_model':{'_target_':'transformers.CLIPModel.from_pretrained','pretrained_model_name_or_path':c['clip_model']},'processor':c['clip_model'],'dataloader_kwargs':{'batch_size':c['test_batch_size'],'num_workers':c['loader_workers']}}
   write(folder/'taskpool'/f'ds100_{n}{suffix}.yaml',taskpool)
 env={'RW_DATASET_ROOT':c['dataset_root'],'RW_SPLITS_ROOT':c['splits_root'],'RW_CLIP_MODEL':c['clip_model'],'RW_CONFIG_ROOT':str(folder),'RW_VAL_BATCH':str(c['validation_batch_size']),'RW_PREPROCESS_BATCH':str(c['preprocess_batch_size']),'DS100_VARIANT':'clean','PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':'/tmp/rw_portable_matplotlib'}
 os.environ.update(env);sys.path[:0]=[str(ROOT/'runtime'),str(ROOT/'vendor')]
 return sets,tasks,mapping

def identity(c,method,n):
 _,aliases,_,mapping=assets(c);sets=json.loads((ROOT/'configs/tasksets.json').read_text());files={}
 for t in sets[str(n)]:
  p=Path(mapping[t]);assert p.is_dir(),('missing expert',t,p)
  for f in sorted(list(p.glob('*.safetensors'))+list(p.glob('pytorch_model*.bin'))):files[str(f)]=dict(size=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns)
  assert any(k.startswith(str(p)+'/') for k in files),('no HF checkpoint weights',t,p)
  check_l14(json.loads((p/'config.json').read_text()))
  for split in ['train','val','test']:
   f=Path(c['splits_root'])/'splits'/aliases.get(t,t)/(split+'.npy');files[str(f)]=dict(sha256=sha(f))
 model_root=Path(c['clip_model'])
 if model_root.is_dir():
  for f in list(model_root.glob('*.safetensors'))+list(model_root.glob('pytorch_model*.bin'))+[model_root/'config.json']:
   if f.exists():files[str(f)]=dict(size=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns)
 frozen={'config':{k:v for k,v in c.items() if k not in ['_config_path','expert_test_file']},'method':method,'n':n,'input_files':files,'code_manifest_sha256':sha(ROOT/'BUNDLE_MANIFEST.json'),'grids_sha256':sha(ROOT/'configs/grids.json')}
 return frozen

def load_context(c,method,n,root):
 init(c);frozen=identity(c,method,n);p=root/'input_identity.json'
 if p.exists():
  stored=json.loads(p.read_text())
  # bundle v2 (2026-10-10): resource-only loader_workers and the code manifest (changes in PROTOCOL_V2.json) are
  # not part of the experiment identity; a setting frozen earlier keeps its stored identity
  strip=lambda x:{**{k:v for k,v in x.items() if k!='code_manifest_sha256'},'config':{k:v for k,v in x['config'].items() if k!='loader_workers'}}
  assert strip(stored)==strip(frozen),'Inputs/config changed; use a fresh output_root'
  frozen=stored
 else:write(p,frozen)
 from backend import Context
 return Context(c,method,n,root,hashlib.sha256(canonical(frozen).encode()).hexdigest())

def grids():return json.loads((ROOT/'configs/grids.json').read_text())
def stage(c,method,n,g):
 root=Path(c['output_root'])/f'{method}_{n}';dest=root/('native_grid' if g==0 else f'gamma_{g:g}');dest.mkdir(parents=True,exist_ok=True)
 with (dest/'.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (dest/'DONE.json').exists():print('Already complete',dest);return
  if g>0:assert (root/'NATIVE_READY.json').exists(),'Run Native search and freeze beta first'
  ctx=load_context(c,method,n,root);ctx.set_gamma(g);ctx.dest=dest
  points=grids()[method];rows=json.loads((dest/'trials.json').read_text()) if (dest/'trials.json').exists() else []
  done={canonical(r['params']) for r in rows};assert len(done)==len(rows)
  for p in sorted(points,key=lambda p:(canonical({k:v for k,v in p.items() if k not in ['scaling_factor','alpha']}),canonical(p))):
   if canonical(p) in done:continue
   start=time.time();sd=ctx.state(p);val,acc=ctx.evaluate(sd);row={'params':p,'gamma':g,'val_mean':val,'val_accs':acc,'seconds':time.time()-start}
   if not rows or choose(rows+[row])==row:
    from adapters import atomic_torch
    atomic_torch(sd,dest/'best.pt');write(dest/'best.json',{**row,'checkpoint_sha256':sha(dest/'best.pt')})
   rows.append(row);write(dest/'trials.json',rows);print('[VAL]',method,n,g,p,val,flush=True)
   del sd;gc.collect();__import__('torch').cuda.empty_cache()
  assert {canonical(r['params']) for r in rows}=={canonical(p) for p in points}
  write(dest/'environment.json',ctx.metadata())
  if g==0:
   import torch
   from adapters import atomic_torch
   best=choose(rows);sd=torch.load(dest/'best.pt',map_location='cpu',weights_only=False)
   if method in __import__('backend').GEOMETRY:
    official=ctx.official_geometry(best['params'])
    for k in sd:torch.testing.assert_close(official[k],sd[k],rtol=1e-4,atol=1e-4)
    va,_=ctx.evaluate(official);assert abs(va-best['val_mean'])<.05,('native parity gate failed',va,best['val_mean'])
    write(root/'native_parity.json',{'official_val':va,'uniform_val':best['val_mean'],'delta_pp':va-best['val_mean'],'rtol':1e-4,'atol':1e-4});sd=official
   val,acc=ctx.evaluate(sd);atomic_torch(sd,root/'reference.pt')
   write(root/'native_selection.json',{**best,'val_mean':val,'val_accs':acc,'checkpoint_sha256':sha(root/'reference.pt')})
   ctx.model.load_state_dict(sd);anchor={t:ctx.cache.correct(ctx.model.vision_model,ctx.proj,ctx.heads,t) for t in ctx.tasks};counts={};raw={};correct={}
   for task in ctx.tasks:
    ctx.model.load_state_dict(ctx.pool.load_model(task).state_dict(),strict=True);ce=ctx.cache.correct(ctx.model.vision_model,ctx.proj,ctx.heads,task);ca=anchor[task]
    k=int((ce & ~ca).sum());size=len(ce);raw[task]=max(k,1)/size;counts[task]={'k':k,'n':size};correct[task]={'reference':''.join('1' if v else '0' for v in ca.tolist()),'expert':''.join('1' if v else '0' for v in ce.tolist())}
   write(root/'beta.json',{'tasks':ctx.tasks,'beta_raw':raw,'counts':counts,'correct':correct,'reference_sha256':sha(root/'reference.pt'),'backbone':'vit_l14','definition':'expert correct AND validation-selected Native incorrect; max(k,1)/n'})
   write(root/'calibration_identity.json',{t:{'task':t,'seed':0,'max_items':1000,'split_sha256':sha(Path(c['splits_root'])/'splits'/__import__('ds100_fb').data_name(t)/'val.npy')} for t in ctx.tasks})
   write(root/'NATIVE_READY.json',{'reference_sha256':sha(root/'reference.pt'),'beta_sha256':sha(root/'beta.json')})
  write(dest/'DONE.json',{'trials':len(rows),'best_sha256':sha(dest/'best.pt'),'gamma':g,'environment':ctx.metadata()})

def validate_experts(c,tasks):
 d=json.loads(Path(c['expert_test_file']).read_text());assert d['format']=='rw_expert_test_v1' and d['backbone']=='vit_l14'
 assert d['clip_model']==c['clip_model'],'Expert denominator belongs to a different CLIP model/head'
 _,aliases,_,_=assets(c)
 for t in tasks:assert d['test_split_sha256'][t]==sha(Path(c['splits_root'])/'splits'/aliases.get(t,t)/'test.npy')
 return d['expert_accuracy_percent']

def final(c,method,n):
 root=Path(c['output_root'])/f'{method}_{n}';root.mkdir(parents=True,exist_ok=True)
 with (root/'.final.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (root/'DONE.json').exists():return
  points=grids()[method];rows=[]
  for g in GAMMAS:
   dest=root/('native_grid' if g==0 else f'gamma_{g:g}');assert (dest/'DONE.json').exists(),('incomplete grid',dest)
   rr=json.loads((dest/'trials.json').read_text());assert {canonical(r['params']) for r in rr}=={canonical(p) for p in points};assert len(rr)==len(points)
   rows.extend(dict(r,source=str(dest)) for r in rr)
  native=json.loads((root/'native_selection.json').read_text());native['source']=str(root/'native_grid')
  # Gamma=0 is the exact officially checked Native model, with its replay score.
  selected=choose([native]+[r for r in rows if r['gamma']>0])
  selection={'native':native,'selected':selected,'gamma_grid':GAMMAS,'native_candidates':len(points),'n_candidates':len(rows),'selection':'validation mean only; gamma0 Native is the exact checked Native checkpoint'}
  if (root/'validation_selection.json').exists():assert json.loads((root/'validation_selection.json').read_text())==selection
  else:write(root/'validation_selection.json',selection)
  write(root/'validation_candidates.json',rows);ctx=load_context(c,method,n,root);expert=validate_experts(c,ctx.tasks)
  import torch
  for name,r in [('native',native),('rw',selected)]:
   dest=root/name
   if (dest/'DONE.json').exists():continue
   checkpoint=root/'reference.pt' if r['gamma']==0 else Path(r['source'])/'best.pt'
   if r['gamma']>0:
    meta=json.loads((Path(r['source'])/'best.json').read_text());assert meta['params']==r['params'] and meta['val_mean']==r['val_mean'];assert meta['checkpoint_sha256']==sha(checkpoint)
   sd=torch.load(checkpoint,map_location='cpu',weights_only=False);replay,_=ctx.evaluate(sd)
   write(dest/'replay.json',{'selected_val':r['val_mean'],'replay_val':replay,'delta_pp':replay-r['val_mean'],'environment':ctx.metadata()})
   assert abs(replay-r['val_mean'])<.05,'Selected checkpoint replay failed; match GPU/batch/environment, do not loosen the gate'
   del ctx.cache;gc.collect();torch.cuda.empty_cache()
   report=rf_report(ctx,sd);write(dest/'report.json',report);write(dest/'DONE.json',{'selected':r,'report_sha256':sha(dest/'report.json'),'checkpoint_sha256':sha(checkpoint),'environment':ctx.metadata()})
   # Rebuild only when another selected model still needs validation replay.
   from reforge_fb import ValCache
   ctx.cache=ValCache(str(n),ctx.processor,'cuda',c['gpu_cache_gib']*2**30,c['loader_workers'])
  x=metrics(json.loads((root/'native/report.json').read_text()),ctx.tasks,expert);y=metrics(json.loads((root/'rw/report.json').read_text()),ctx.tasks,expert)
  write(root/'pair.json',{'method':method,'n':n,'native':x,'rw':y,'selected_gamma':selected['gamma'],'backbone':'vit_l14','selection_sha256':sha(root/'validation_selection.json')});write(root/'DONE.json',{'pair_sha256':sha(root/'pair.json')})

def rf_report(ctx,sd):
 import reforge_fb as rf
 return rf.test_eval(ctx.fabric,str(ctx.n),sd)

def experts(c):
 sets,tasks,mapping=init(c)
 import torch,lightning as L,reforge_fb as rf
 from transformers import CLIPVisionModel
 fabric=L.Fabric(accelerator='cuda',devices=1);fabric.launch();path=Path(c['expert_test_file']);d=json.loads(path.read_text()) if path.exists() else {'format':'rw_expert_test_v1','backbone':'vit_l14','clip_model':c['clip_model'],'expert_accuracy_percent':{},'test_split_sha256':{}}
 assert d['clip_model']==c['clip_model'] and d['backbone']=='vit_l14'
 for task in tasks:
  if task in d['expert_accuracy_percent']:continue
  n=next(n for n in c['task_counts'] if task in sets[str(n)]);m=CLIPVisionModel.from_pretrained(mapping[task]);sd=m.state_dict();report=rf.test_eval(fabric,str(n),sd,tasks=[task]);del m,sd
  d['expert_accuracy_percent'][task]=100*report[task]['accuracy'];_,aliases,_,_=assets(c);d['test_split_sha256'][task]=sha(Path(c['splits_root'])/'splits'/aliases.get(task,task)/'test.npy');write(path,d);print('[EXPERT TEST]',task,d['expert_accuracy_percent'][task],flush=True)

def plan(c):
 points=grids();jobs=[]
 for m in c['methods']:
  for n in c['task_counts']:
   jobs.append({'method':m,'n':n,'native_candidates':len(points[m]),'combined_candidates':6*len(points[m]),'stages':['native',*[f'gamma:{g:g}' for g in GAMMAS[1:]],'final'],'experimental':m=='doge'})
 return {'backbone':'vit_l14','gamma_grid':GAMMAS,'settings':jobs,'total_settings':len(jobs),'total_candidates':sum(j['combined_candidates'] for j in jobs)}

def doctor(c,with_assets):
 verify();p=plan(c);print(json.dumps({'config_valid':True,'planned_settings':p['total_settings'],'native_counts':{m:len(v) for m,v in grids().items()},'backbone':'vit_l14','gamma_grid':GAMMAS},indent=2))
 if not with_assets:return
 _,aliases,tasks,mapping=assets(c)
 for t in tasks:
  folder=Path(mapping[t]);check_l14(json.loads((folder/'config.json').read_text()));assert list(folder.glob('*.safetensors')) or list(folder.glob('pytorch_model*.bin'))
  assert (Path(c['dataset_root'])/'data'/aliases.get(t,t)).is_dir(),('missing images',t)
  for split in ['train','val','test']:assert (Path(c['splits_root'])/'splits'/aliases.get(t,t)/(split+'.npy')).exists()
 from transformers import AutoConfig
 check_l14(AutoConfig.from_pretrained(c['clip_model']).to_dict(),full=True);print('L/14 architecture, expert folders and dataset directories verified')

def collect(c):
 rows=[]
 for m in c['methods']:
  for n in c['task_counts']:
   root=Path(c['output_root'])/f'{m}_{n}';p=root/'pair.json';rows.append(json.loads(p.read_text()) if (root/'DONE.json').exists() else {'method':m,'n':n})
 lines=['# ViT-L/14: Native grid vs recovery-aware weighting','','Models selected by validation mean. Native and +RW tail20 re-ranked independently.','','| Method | Tasks | Native acc | +RW acc | Native tail20 | +RW tail20 | Gamma |','| --- | --- | --- | --- | --- | --- | --- |']
 for r in rows:
  a=r.get('native',{});b=r.get('rw',{});v=[NAMES[r['method']],r['n'],a.get('acc'),b.get('acc'),a.get('tail20'),b.get('tail20'),r.get('selected_gamma')];lines.append('| '+' | '.join('**' if x is None else f'{x:.2f}' if isinstance(x,float) else str(x) for x in v)+' |')
 out=Path(c['output_root']);out.mkdir(parents=True,exist_ok=True);(out/'RESULTS.md').write_text('\n'.join(lines)+'\n');write(out/'results.json',{'rows':rows,'completed':sum('rw' in r for r in rows),'expected':len(rows)});print('Results',sum('rw' in r for r in rows),'/',len(rows))

def verify():
 m=json.loads((ROOT/'BUNDLE_MANIFEST.json').read_text())
 for name,digest in m['sha256'].items():assert sha(ROOT/name)==digest,('bundle modified',name)

def main():
 a=argparse.ArgumentParser();a.add_argument('command',choices=['plan','doctor','init','experts','native','gamma','final','collect','verify']);a.add_argument('--config',default=str(ROOT/'config.vitl14.example.json'));a.add_argument('--method',choices=METHODS);a.add_argument('--n',type=int,choices=[8,14,20,50,100]);a.add_argument('--gamma',type=float,choices=GAMMAS[1:]);a.add_argument('--assets',action='store_true');x=a.parse_args()
 if x.command=='verify':verify();print('Bundle hashes verified');return
 c=config(x.config)
 if x.command=='plan':print(json.dumps(plan(c),indent=2));return
 if x.command=='doctor':doctor(c,x.assets);return
 if x.command=='init':init(c);print('Runtime configs generated',c['output_root']);return
 if x.command=='collect':collect(c);return
 verify()
 if x.command=='experts':experts(c);return
 assert x.method in c['methods'] and x.n in c['task_counts'],'Setting not enabled in configuration'
 if x.command=='native':stage(c,x.method,x.n,0)
 elif x.command=='gamma':assert x.gamma is not None;stage(c,x.method,x.n,x.gamma)
 elif x.command=='final':final(c,x.method,x.n)
if __name__=='__main__':main()
