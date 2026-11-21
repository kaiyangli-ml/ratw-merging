"""Config-driven CLIP scorer: the 55-table protocol, independent of B/32 size."""
import os,gc
from pathlib import Path
import numpy as np
import torch
import lightning as L
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from fusion_bench import instantiate
import ds100_fb
from sweep import setup
CONFIG=Path(os.environ['RW_CONFIG_ROOT']);MODEL=os.environ['RW_CLIP_MODEL']

def fabric_and_pools(n):
 fabric=L.Fabric(accelerator='cuda',devices=1);fabric.launch()
 pool=setup(instantiate(OmegaConf.load(CONFIG/'modelpool'/f'ds100c_{n}_test.yaml')),fabric)
 return fabric,pool

def test_eval(fabric,n,vision_sd,tasks=None):
 from transformers import CLIPVisionModel
 model=CLIPVisionModel.from_pretrained(MODEL);model.load_state_dict(vision_sd,strict=True)
 cfg=OmegaConf.load(CONFIG/'taskpool'/f'ds100_{n}.yaml')
 if tasks is not None:
  cfg.test_datasets={t:cfg.test_datasets[t] for t in tasks}
 pool=setup(instantiate(cfg),fabric)
 return pool.evaluate(model)

def zero_shot_heads(tasks,device):
 from fusion_bench.models.hf_clip import HFCLIPClassifier
 from fusion_bench.tasks.clip_classification import get_classnames_and_templates
 from transformers import CLIPModel,CLIPProcessor
 clip=CLIPModel.from_pretrained(MODEL).to(device).eval();processor=CLIPProcessor.from_pretrained(MODEL)
 assert clip.config.projection_dim==768 and clip.config.text_config.hidden_size==768, 'Use the complete L/14 text/projection assets'
 clf=HFCLIPClassifier(clip,processor=processor);heads={}
 for t in tasks:
  clf.set_classification_task(*get_classnames_and_templates(t));heads[t]=clf.zeroshot_weights.detach().float().to(device)
  assert heads[t].shape[1]==clip.config.projection_dim
 proj=clip.visual_projection
 assert proj.in_features==clip.config.vision_config.hidden_size and proj.out_features==clip.config.projection_dim
 del clf,clip;gc.collect();torch.cuda.empty_cache()
 return heads,proj,processor

class ValCache:
 def __init__(self,n,processor,device,gpu_bytes=0,workers=2):
  from fusion_bench.dataset.image_dataset import ImageClassificationDataset
  cfg=OmegaConf.load(CONFIG/'taskpool'/f'ds100_{n}_valsub.yaml');self.device=device;self.data={}
  batch=int(os.environ.get('RW_PREPROCESS_BATCH','64'))
  for task,dcfg in cfg.test_datasets.items():
   ds=ImageClassificationDataset(instantiate(dcfg),processor);xs=[];ys=[]
   for x,y in DataLoader(ds,batch_size=batch,num_workers=workers):xs.append(x.half());ys.append(torch.as_tensor(y))
   self.data[task]=[torch.cat(xs),torch.cat(ys)]
  total=sum(x.numel()*2 for x,_ in self.data.values());self.on_gpu=total<=gpu_bytes
  for v in self.data.values():v[0]=v[0].to(device) if self.on_gpu else v[0].pin_memory();v[1]=v[1].to(device)
  print('[val cache]',len(self.data),'tasks',round(total/2**30,2),'GiB','GPU' if self.on_gpu else 'pinned host',flush=True)
 @torch.no_grad()
 def correct(self,vision,proj,heads,task,bs=None):
  bs=bs or int(os.environ['RW_VAL_BATCH']);X,Y=self.data[task];out=[]
  for i in range(0,len(X),bs):
   x=X[i:i+bs].to(self.device,non_blocking=True).float()
   with torch.autocast('cuda',dtype=torch.bfloat16):e=proj(vision(pixel_values=x).pooler_output)
   e=e.float();e=e/e.norm(dim=-1,keepdim=True);out.append(((e@heads[task].T).argmax(1)==Y[i:i+bs]).cpu())
  return torch.cat(out)
 def score(self,vision,proj,heads,bs=None):
  acc={}
  for t in self.data:
   correct=self.correct(vision,proj,heads,t,bs);acc[t]=100.0*int(correct.sum())/correct.numel()
  return float(np.mean(list(acc.values()))),acc
