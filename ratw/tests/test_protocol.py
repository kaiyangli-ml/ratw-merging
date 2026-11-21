import json,unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from protocol import choose,metrics,check_l14,GAMMAS,METHODS
class Protocol(unittest.TestCase):
 def test_gamma_zero_wins_equal_validation(self):
  rows=[{'val_mean':70.,'params':{'x':1},'gamma':3},{'val_mean':70.,'params':{'x':1},'gamma':0}]
  self.assertEqual(choose(rows)['gamma'],0)
 def test_tail_is_reselected_not_fixed_native_tail(self):
  tasks=list('abcde');expert={t:100 for t in tasks}
  native={t:{'accuracy':v/100} for t,v in zip(tasks,[10,20,30,40,50])};rw={t:{'accuracy':v/100} for t,v in zip(tasks,[90,25,30,40,50])}
  self.assertEqual(metrics(native,tasks,expert)['tail_tasks'],['a']);self.assertEqual(metrics(rw,tasks,expert)['tail_tasks'],['b']);self.assertEqual(metrics(rw,tasks,expert)['tail20'],25)
 def test_retention_uses_expert_denominator_and_no_clipping(self):
  x=metrics({'a':{'accuracy':.75}},['a'],{'a':50});self.assertEqual(x['tail20'],150)
 def test_b32_metadata_is_rejected(self):
  with self.assertRaises(AssertionError):check_l14({'hidden_size':768,'num_hidden_layers':12,'patch_size':32,'image_size':224,'projection_dim':512},True)
 def test_l14_metadata_is_accepted(self):
  self.assertEqual(check_l14({'vision_config':{'hidden_size':1024,'num_hidden_layers':24,'patch_size':14,'image_size':224},'projection_dim':768},True)['num_hidden_layers'],24)
 def test_grid_coverage_and_identical_original_grids(self):
  g=json.loads((ROOT/'configs/grids.json').read_text());self.assertEqual(set(g),set(METHODS));self.assertEqual(len(METHODS)*5,55)
  expected={'regmean':28,'lot':10,'fisher':10,'regmean_plusplus':18,'doge':120,'wudi':8,'task_arithmetic':13,'ties_merging':71,'tsv_m':15,'iso_cts':57,'ace_merging':216}
  self.assertEqual({m:len(p) for m,p in g.items()},expected)
  self.assertEqual(GAMMAS,[0,.25,.5,1,2,3])
  for p in g.values():self.assertEqual(len({json.dumps(x,sort_keys=True) for x in p}),len(p))
if __name__=='__main__':unittest.main()
