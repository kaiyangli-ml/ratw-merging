"""Portable orchestration around the exact native reconstruction adapters."""
import gc,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import CLIPVisionModel
from fusion_bench import instantiate
from protocol import canonical,sha,write
import reforge_fb as rf,sweep,bl_methods as bl,algorithms as alg
from adapters import Adapter,atomic_torch
from wudi_optimizer import wudi_checkpoints

GEOMETRY={'task_arithmetic','ties_merging','tsv_m','iso_cts','ace_merging'}
class Context:
 def __init__(self,cfg,method,n,root,identity):
  self.cfg,self.method,self.n,self.root=cfg,method,n,root;self.identity=identity
  torch.set_num_threads(cfg['cpu_threads']);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  assert torch.cuda.is_available(),'Actual searches need a CUDA GPU'
  self.fabric,self.pool=rf.fabric_and_pools(str(n));self.tasks=list(self.pool.model_names)
  self.model=CLIPVisionModel.from_pretrained(cfg['clip_model']).cuda().eval();self.depth=self.model.config.num_hidden_layers
  assert self.depth==24 and self.model.config.hidden_size==1024 and self.model.config.patch_size==14
  self.heads,self.proj,self.processor=rf.zero_shot_heads(self.tasks,'cuda')
  assert self.proj.out_features==768
  self.cache=rf.ValCache(str(n),self.processor,'cuda',gpu_bytes=cfg['gpu_cache_gib']*2**30,workers=cfg['loader_workers'])
  self.pre=self.experts=None;self.adapter=None;self.rm_cache={};self.lot_cache=None
  self.reference=None;self.pi=None;self.rows=[];self.dest=None
  if method in GEOMETRY:
   self.pre,self.experts=bl.load_states(self.pool)
   self.adapter=Adapter(method,self.pre,self.experts,root/'factors',identity,device='cuda')
 def set_gamma(self,gamma):
  self.gamma=gamma
  if gamma>0:
   self.reference=torch.load(self.root/'reference.pt',map_location='cpu',weights_only=False)
   b=json.loads((self.root/'beta.json').read_text());assert b['reference_sha256']==sha(self.root/'reference.pt');assert b['tasks']==self.tasks
   if self.method in GEOMETRY:
    from adapters import weights_for
    self.pi=weights_for(b,self.tasks,gamma)
   else:
    p=torch.tensor([b['beta_raw'][t]**gamma for t in self.tasks],dtype=torch.float32);self.pi=p/p.mean()
  else:self.pi=torch.ones(len(self.tasks))
 def evaluate(self,sd):
  assert all(bool(v.isfinite().all()) for v in sd.values() if v.is_floating_point())
  self.model.load_state_dict(sd,strict=True);return self.cache.score(self.model.vision_model,self.proj,self.heads)
 def metadata(self):return {'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,'depth':self.depth,'hidden_size':self.model.config.hidden_size,'projection_dim':self.proj.out_features,'validation_batch':self.cfg['validation_batch_size'],'test_batch':self.cfg['test_batch_size'],'precision':'validation bf16, TF32 off','job_id':os.environ.get('SLURM_JOB_ID'),'backbone':'vit_l14','hf_commit':getattr(self.model.config,'_commit_hash',None)}
 def official_geometry(self,params):
  paths={'task_arithmetic':'task_arithmetic.yaml','ties_merging':'ties_merging.yaml','tsv_m':'task_singular_vector/TaskSingularVectorMerging.yaml','iso_cts':'isotropic_merging/iso_cts.yaml'}
  p=Path(__file__).parent/'runtime/ace_merging.yaml' if self.method=='ace_merging' else sweep.FBCONF/'method'/paths[self.method]
  cfg=OmegaConf.merge(sweep.load_yaml(p),params);m=sweep.setup(instantiate(cfg),self.fabric)
  torch.manual_seed(self.cfg['seed']);np.random.seed(self.cfg['seed']);model=m.run(self.pool)
  sd={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};del m,model;gc.collect();torch.cuda.empty_cache();return sd
 def state(self,params):
  self.rows=[];torch.manual_seed(self.cfg['seed']);np.random.seed(self.cfg['seed'])
  if self.method in GEOMETRY:return self.adapter.state(params,self.pi)
  if self.method=='regmean':return self.regmean(params)
  if self.method=='lot':return self.lot(params)
  if self.method=='wudi':return self.wudi(params)
  if self.method=='fisher':return self.fisher(params)
  if self.method=='regmean_plusplus':return self.rpp(params)
  if self.method=='doge':return self.doge(params)
  raise ValueError(self.method)
 def regmean(self,params):
  import fusion_bench.method.regmean.regmean as core
  count=params['num_regmean_examples']
  if count not in self.rm_cache:
   cap={};original=core.merging_with_regmean_weights
   def capture(models_to_merge_param_dict,models_to_merge_regmean_weights_list,reduce_non_diagonal_ratio=1.,weight_transpose=True):
    values,grams=models_to_merge_param_dict,models_to_merge_regmean_weights_list
    cap['params']={k:[v.detach().cpu() for v in vs] for k,vs in values.items()};cap['grams']=grams
    return {k:vs[0] for k,vs in cap['params'].items()}
   cfg=OmegaConf.merge(sweep.load_yaml(sweep.FBCONF/'method/regmean/clip_regmean.yaml'),{'num_regmean_examples':count,'reduce_non_diagonal_ratio':.95})
   method=sweep.setup(instantiate(cfg),self.fabric);core.merging_with_regmean_weights=capture;rf.ds100_fb.ACCESS={}
   try:merged=method.run(self.pool);del merged
   finally:core.merging_with_regmean_weights=original
   write(self.root/f'calibration_regmean_{count}.json',{f'{t}/{s}':ix for (t,s),ix in rf.ds100_fb.ACCESS.items()});rf.ds100_fb.ACCESS=None
   self.rm_cache.clear();self.rm_cache[count]=cap
  cap=self.rm_cache[count];ratio=params['reduce_non_diagonal_ratio']
  if self.gamma==0:sd=core.merging_with_regmean_weights(cap['params'],cap['grams'],ratio,weight_transpose=True)
  else:sd=alg.regmean_weighted(cap['params'],cap['grams'],self.reference,self.pi,ratio,core.merging_with_regmean_weights,core.reduce_non_diagonal_elements,'beta','cuda',self.rows)
  pre=self.pool.load_pretrained_model().state_dict();return {**{k:v.detach().cpu().clone() for k,v in pre.items()},**{k:v.detach().cpu().clone() for k,v in sd.items()}}
 def lot(self,params):
  if self.lot_cache is None:
   self.pre,self.experts=bl.load_states(self.pool);examples=[];indices={}
   for task in self.tasks:
    x,info=bl.lot_exemplars(self.pool,task,64,self.cfg['seed']);examples.append(x);indices[task]=info
   self.lot_cache=alg.lot_collect(self.pre,self.experts,lambda sd:bl.build_model(self.pool,sd),examples,bl.lot_kind,'cuda');write(self.root/'calibration_lot.json',indices)
  tv,stats,tvs=self.lot_cache
  if self.gamma==0:delta=tv
  else:delta=alg.lot_weighted(tvs,stats,{k:self.reference[k]-self.pre[k] for k in tv},self.pi,'beta',bl.lot_kind,'cuda',self.rows,deployment_scale=1.)
  return {k:(self.pre[k]+params['scaling_factor']*delta[k]).detach().cpu() if k in delta else self.pre[k].clone() for k in self.pre}
 def wudi(self,params):
  if self.pre is None:self.pre,self.experts=bl.load_states(self.pool)
  steps=[100,200,400,800,1600,3200,6400,12800];folder=self.dest/'modules';folder.mkdir(exist_ok=True)
  for key in self.pre:
   p=folder/(key+'.pt')
   if p.exists():continue
   V=torch.stack([(ft[key]-self.pre[key]).cuda() for ft in self.experts])
   C=torch.zeros_like(self.pre[key],device='cuda') if self.gamma==0 else (self.reference[key]-self.pre[key]).cuda()
   result=wudi_checkpoints(V,C,self.pi.cuda(),'baseline' if self.gamma==0 else 'beta',steps);atomic_torch(result,p)
   del V,C,result;gc.collect();torch.cuda.empty_cache();print('[WUDI MODULE]',key,flush=True)
  return {key:self.pre[key]+torch.load(folder/(key+'.pt'),map_location='cpu',weights_only=False)[params['iter_num']] for key in self.pre}
 def fisher(self,params):
  import fusion_bench.method.fisher_merging.fisher_merging as core
  import fisher_adapter
  original=core.merging_with_fisher_weights
  def weighted(models_to_merge_param_dict,models_to_merge_fisher_weights_list,fisher_scaling_coefficients,normalize_fisher_weight=True,minimal_fisher_weight=1e-6):return fisher_adapter.weighted(models_to_merge_param_dict,models_to_merge_fisher_weights_list,fisher_scaling_coefficients,normalize_fisher_weight,minimal_fisher_weight,self.reference,self.pi,'beta',self.rows)
  method=sweep.setup(instantiate(OmegaConf.merge(sweep.load_yaml(sweep.FBCONF/'method/fisher_merging/clip_fisher_merging.yaml'),params)),self.fabric)
  if self.gamma>0:core.merging_with_fisher_weights=weighted
  try:
   with torch.enable_grad():model=method.run(self.pool)
   return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  finally:core.merging_with_fisher_weights=original;gc.collect();torch.cuda.empty_cache()
 def rpp(self,params):
  import fusion_bench.method.regmean_plusplus.regmean_plusplus as core
  original=core.merging_with_regmean_weights;layer=0
  def weighted(models_to_merge_param_dict,models_to_merge_regmean_weights_list,reduce_non_diagonal_ratio=1.,weight_transpose=True):
   nonlocal layer
   values,grams=models_to_merge_param_dict,models_to_merge_regmean_weights_list
   assert weight_transpose;assert len(grams)==len(self.tasks)
   wg=[dict(g) for g in grams]
   for name,vs in values.items():
    module=name.rsplit('.',1)[0]
    if not name.endswith('.weight') or module not in grams[0]:continue
    key=f'vision_model.encoder.layers.{layer}.{name}';C=self.reference[key].to(vs[0].device)
    d=torch.stack([alg.drift(C,v,core.reduce_non_diagonal_elements(g[module].to(v.device),reduce_non_diagonal_ratio)) for v,g in zip(vs,grams)])
    w,_=alg.task_weights('beta',self.pi,d)
    for i,g in enumerate(grams):wg[i][module]=g[module]*float(w[i])
    alg.record(self.rows,key,'beta',d,w,False,0.)
   result=original(values,wg,reduce_non_diagonal_ratio,weight_transpose=True);layer+=1;return result
  cfgm=OmegaConf.merge(sweep.load_yaml(sweep.FBCONF/'method/regmean_plusplus/clip_regmean_plusplus.yaml'),params)
  lm=os.environ.get('RW_RPP_LOWMEM','auto')  # bundle v2 fix 5: low-GPU-memory RegMean++ (bitwise equal)
  if lm=='1' or (lm=='auto' and len(self.tasks)>=50):cfgm._target_='lowmem_rpp.RegMeanPPLowMem2'
  method=sweep.setup(instantiate(cfgm),self.fabric)
  if self.gamma>0:core.merging_with_regmean_weights=weighted
  try:
   with torch.no_grad():model=method.run(self.pool)
   if self.gamma>0:assert layer==self.depth,('all L/14 layers must be reweighted',layer,self.depth)
   return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
  finally:core.merging_with_regmean_weights=original;gc.collect();torch.cuda.empty_cache()
 def doge(self,params):
  from doge_adapter import WeightedDOGE
  method=sweep.setup(WeightedDOGE(**params),self.fabric)
  pre=self.pool.load_pretrained_model().state_dict();delta=None if self.gamma==0 else {k:self.reference[k]-v.cpu() for k,v in pre.items()}
  method.configure_weights('baseline' if self.gamma==0 else 'beta',None if self.gamma==0 else self.pi.cuda(),delta,self.rows)
  with torch.enable_grad():model=method.run(self.pool)
  return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
