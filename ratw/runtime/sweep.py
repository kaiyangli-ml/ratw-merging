"""Minimal portable facade used by the preserved native implementations."""
import os
from pathlib import Path
import torch
from omegaconf import OmegaConf
FBCONF=Path(__file__).resolve().parents[1]/'vendor/fusion_bench_config'
GRIDS={'task_arithmetic':('task_arithmetic',{}),'ties_merging':('ties_merging',{}),'iso_cts':('isotropic_merging/iso_cts',{})}
def load_yaml(p):
 cfg=OmegaConf.load(p)
 if "defaults" in cfg:del cfg["defaults"]
 return cfg
def setup(obj,fabric):
 if hasattr(obj,'_fabric_instance'):obj._fabric_instance=fabric
 if hasattr(obj,'_fabric'):obj._fabric=fabric
 return obj
