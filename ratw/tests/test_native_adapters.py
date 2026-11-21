"""Small CPU correctness checks, not benchmark experiments or extra ablations."""
import os,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'runtime'),str(ROOT/'vendor'),str(ROOT)]
os.environ.update(RW_DATASET_ROOT='/nonexistent',RW_SPLITS_ROOT=str(ROOT.parent/'datasets'),RW_CLIP_MODEL='openai/clip-vit-large-patch14')
import torch
from adapters import ties_merge,spectral_factors,spectral_reconstruct,ace_mean,ace_factors,ace_reconstruct
from fusion_bench.method.ties_merging.ties_merging_utils import ties_merging,state_dict_to_vector
import bl_methods as bl
from doge_adapter import Native,losses
from fusion_bench.method.isotropic_merging.iso_utils import iso_cts
from fusion_bench.method.task_singular_vector.utils.TSVM_utils import compute_and_sum_svd_mem_reduction
class Adapters(unittest.TestCase):
 def test_ties_weighted_ones_matches_full_native(self):
  torch.manual_seed(4);pre={'w':torch.randn(3,5),'b':torch.randn(3)};fts=[{k:v+torch.randn_like(v) for k,v in pre.items()} for _ in range(3)]
  keys=list(pre);flat=torch.stack([state_dict_to_vector({k:e[k]-pre[k] for k in keys},[]) for e in fts])
  for mode in ['sum','mean']:
   actual=ties_merge(pre,fts,keys,torch.ones(3),20,mode);native=ties_merging(flat,20,mode)
   torch.testing.assert_close(state_dict_to_vector(actual,[]),native,rtol=1e-5,atol=1e-5)
 def test_doge_native_loss_and_gradient(self):
  torch.manual_seed(0);v=torch.randn(3,4,5);d=torch.randn(4,5,requires_grad=True);a=torch.tensor([.2,.3,.4])
  native=Native.taskvector_loss(None,v,d,a);weighted=losses(v,d,a).sum();torch.testing.assert_close(native,weighted)
  torch.testing.assert_close(torch.autograd.grad(native,d,retain_graph=True)[0],torch.autograd.grad(weighted,d)[0])
 def test_ace_uniform_native_mean_exact(self):
  xs=[torch.randn(5) for _ in range(3)];torch.testing.assert_close(ace_mean(xs,torch.ones(3),'cpu'),torch.stack(xs).mean(0),rtol=0,atol=0)
 def test_ace_gate_native_formula(self):
  torch.manual_seed(7);xs=[torch.randn(6,4) for _ in range(3)]
  f=ace_factors(xs,torch.ones(3),1e-5,'cpu')
  native,_,_=bl.ace_layer(xs,1e-5,.5,device='cpu');torch.testing.assert_close(ace_reconstruct(f,.5,'cpu'),native,rtol=1e-4,atol=1e-4)
 def test_tsv_native_five_factor_arithmetic(self):
  torch.manual_seed(73);xs=[torch.randn(9,7) for _ in range(3)];f=spectral_factors(xs,'tsv_m','cpu')
  native=compute_and_sum_svd_mem_reduction([{'w':x} for x in xs],accelerator='cpu')['w']
  torch.testing.assert_close(spectral_reconstruct(f,torch.ones(3),'cpu'),native,rtol=1e-5,atol=1e-6)
 def test_iso_native_common_component(self):
  torch.manual_seed(73);xs=[torch.randn(9,7) for _ in range(3)];f=spectral_factors(xs,'iso_cts','cpu',.6)
  native=iso_cts([{'w':x} for x in xs],.6,accelerator='cpu')['w'];torch.testing.assert_close(spectral_reconstruct(f,torch.ones(3),'cpu'),native)
 def test_l14_projection_shape(self):
  proj=torch.nn.Linear(1024,768,bias=False);heads=torch.randn(7,768);scores=proj(torch.randn(2,1024))@heads.T;self.assertEqual(tuple(scores.shape),(2,7))
if __name__=='__main__':unittest.main()
