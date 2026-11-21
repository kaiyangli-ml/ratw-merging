"""Exercise real native keyword-call interfaces and all 24 RPP layers on CPU."""
import os,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'runtime'),str(ROOT/'vendor'),str(ROOT)]
os.environ.update(RW_DATASET_ROOT='/nonexistent',RW_SPLITS_ROOT=str(ROOT.parent/'datasets'),RW_CLIP_MODEL='openai/clip-vit-large-patch14',RW_CONFIG_ROOT='/nonexistent',RW_VAL_BATCH='128')
import torch,backend
class Hooks(unittest.TestCase):
 def context(self):
  c=backend.Context.__new__(backend.Context);c.cfg={'seed':0};c.gamma=1;c.pi=torch.ones(2);c.tasks=['a','b'];c.rows=[];c.depth=24;c.fabric=SimpleNamespace();c.pool=SimpleNamespace();return c
 def test_fisher_real_keyword_interface_and_uniform_result(self):
  import fusion_bench.method.fisher_merging.fisher_merging as core
  c=self.context();c.reference={'w':torch.zeros(3)};values={'w':[torch.ones(3),3*torch.ones(3)]};fishers=[{'w':torch.ones(3)},{'w':torch.ones(3)}]
  def run(pool):
   result=core.merging_with_fisher_weights(models_to_merge_param_dict=values,models_to_merge_fisher_weights_list=fishers,fisher_scaling_coefficients=torch.ones(2)/2,normalize_fisher_weight=False,minimal_fisher_weight=1e-6)
   return SimpleNamespace(state_dict=lambda:result)
  with patch('backend.instantiate',return_value=SimpleNamespace(run=run)):
   result=c.fisher({'num_fisher_examples':64,'normalize_fisher_weight':False})
  torch.testing.assert_close(result['w'],2*torch.ones(3))
 def test_regmean_real_keyword_interface(self):
  import fusion_bench.method.regmean.regmean as core
  c=self.context();c.gamma=0;c.rm_cache={};c.reference={};values={'w.weight':[torch.ones(3,4),3*torch.ones(3,4)]};grams=[{'w':torch.eye(4)} for _ in range(2)]
  c.pool=SimpleNamespace(load_pretrained_model=lambda:SimpleNamespace(state_dict=lambda:{'w.weight':torch.zeros(3,4)}))
  def run(pool):
   result=core.merging_with_regmean_weights(models_to_merge_param_dict=values,models_to_merge_regmean_weights_list=grams,reduce_non_diagonal_ratio=.95,weight_transpose=True)
   return SimpleNamespace(state_dict=lambda:result)
  with tempfile.TemporaryDirectory() as tmp,patch('backend.instantiate',return_value=SimpleNamespace(run=run)):
   c.root=Path(tmp);result=c.regmean({'num_regmean_examples':64,'reduce_non_diagonal_ratio':.95})
  torch.testing.assert_close(result['w.weight'],2*torch.ones(3,4))
 def test_rpp_covers_24_layers_and_rejects_12(self):
  import fusion_bench.method.regmean_plusplus.regmean_plusplus as core
  for count in [24,12]:
   c=self.context();c.reference={f'vision_model.encoder.layers.{i}.self_attn.q_proj.weight':torch.zeros(3,4) for i in range(24)}
   def run(pool):
    for _ in range(count):core.merging_with_regmean_weights(models_to_merge_param_dict={'self_attn.q_proj.weight':[torch.ones(3,4),3*torch.ones(3,4)]},models_to_merge_regmean_weights_list=[{'self_attn.q_proj':torch.eye(4)} for _ in range(2)],reduce_non_diagonal_ratio=.95,weight_transpose=True)
    return SimpleNamespace(state_dict=lambda:{'result':torch.ones(1)})
   with patch('backend.instantiate',return_value=SimpleNamespace(run=run)):
    if count==24:c.rpp({'num_regmean_examples':64,'reduce_non_diagonal_ratio':.95})
    else:
     with self.assertRaises(AssertionError):c.rpp({'num_regmean_examples':64,'reduce_non_diagonal_ratio':.95})
if __name__=='__main__':unittest.main()
