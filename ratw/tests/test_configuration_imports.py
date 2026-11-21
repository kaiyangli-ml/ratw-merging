import os,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'runtime'),str(ROOT/'vendor'),str(ROOT)]
os.environ.update(RW_DATASET_ROOT='/nonexistent',RW_SPLITS_ROOT=str(ROOT.parent/'datasets'),RW_CLIP_MODEL='openai/clip-vit-large-patch14')
from fusion_bench import instantiate
import sweep
class ConfigImports(unittest.TestCase):
 def test_real_native_config_constructors(self):
  names=['task_arithmetic.yaml','ties_merging.yaml','task_singular_vector/TaskSingularVectorMerging.yaml','isotropic_merging/iso_cts.yaml','regmean/clip_regmean.yaml','regmean_plusplus/clip_regmean_plusplus.yaml','fisher_merging/clip_fisher_merging.yaml']
  for name in names:
   with self.subTest(name=name):self.assertIsNotNone(instantiate(sweep.load_yaml(sweep.FBCONF/'method'/name)))
 def test_portable_backend_import_does_not_download_models(self):
  os.environ['RW_CONFIG_ROOT']='/nonexistent';os.environ['RW_VAL_BATCH']='128'
  import backend
  self.assertEqual(len(backend.GEOMETRY),5)
if __name__=='__main__':unittest.main()
