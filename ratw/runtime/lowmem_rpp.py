"""Low-GPU-memory RegMean++ for the L/14 50 / 100-task sets (2026-10-07). FusionBench 0.2.33's
RegMeanAlgorithmPlusPlus.run moves EVERY expert to the GPU up front (100 x 1.2 GB for L/14 does not fit 80 / 48 GB).
RegMeanPPLowMem.run is that method verbatim except for device placement only:
  - experts stay on the CPU; layer i of each expert is moved to the GPU right before its RegMean weights are computed
    (exactly the module the native run would use there) and back to the CPU after layer i is merged;
  - the embedding average is taken on the GPU as in the native run (parameters moved there first).
Every arithmetic op runs on the same device with the same inputs as natively, so the merged model is bitwise equal
(checked by check_lowmem.py on a small pool). merging_with_regmean_weights is looked up on the module at call time,
so the reweighting scripts' interception of it still applies. Enabled by RW_LOWMEM=1 (shim/sweep.load_yaml)."""
from collections import defaultdict

import torch
from tqdm import tqdm

import fusion_bench.method.regmean_plusplus.regmean_plusplus as core
from fusion_bench.method.regmean_plusplus.clip_regmean_plusplus import RegMeanAlgorithmForCLIPPlusPlus
from fusion_bench.modelpool import BaseModelPool


class RegMeanPPLowMem(RegMeanAlgorithmForCLIPPlusPlus):
    def _merge_embedding_on(self, models_to_merge_dict, device):
        params = defaultdict(list)
        for m in models_to_merge_dict.values():
            for name, p in m.state_dict().items():
                if name.startswith("vision_model.embeddings") or name.startswith("vision_model.pre_layrnorm"):
                    params[name].append(p.to(device))
        return {k: torch.stack(v).mean(dim=0) for k, v in params.items()}

    def run(self, modelpool: BaseModelPool, **kwargs):
        regmean_utils = core.regmean_utils
        if not isinstance(modelpool, BaseModelPool):
            modelpool = BaseModelPool(modelpool)
        self.modelpool = modelpool
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        models_to_merge_dict = {name: model for name, model in modelpool.named_models()}      # CPU (lowmem)
        self.on_regmean_start()
        merged_model = modelpool.load_pretrained_model().to(device)
        merged_params_dict = {}
        merged_embedding_dict = self._merge_embedding_on(models_to_merge_dict, device)
        merged_model.load_state_dict(merged_embedding_dict, strict=False)
        with torch.no_grad():
            with self.profile("merging models"), self.profile("computing first layer input"):
                batches_input_dict = defaultdict(list)
                for name in tqdm(models_to_merge_dict.keys(), desc="computing input for first layer"):
                    dataset = modelpool.load_train_dataset(name)
                    batches_input_dict[name] = self.get_input_for_first_layer(merged_model, dataset)
            backbone_layers = self.get_layers(merged_model)
            num_layers = len(backbone_layers)
            models_to_merge_layers_dict = defaultdict(list)
            for name, model in models_to_merge_dict.items():
                models_to_merge_layers_dict[name] = self.get_layers(model)
            param_names_to_merge = None
            for layer_idx, backbone_layer in tqdm(enumerate(backbone_layers), desc="merging layers", total=num_layers):
                models_to_merge_param_dict = defaultdict(list)
                models_to_merge_regmean_weights_list = []
                for name, layers_to_merge in models_to_merge_layers_dict.items():
                    layer_to_merge = layers_to_merge[layer_idx].to(device)                    # lowmem: on demand
                    param_dict = layer_to_merge.state_dict()
                    if param_names_to_merge is None:
                        param_names_to_merge = regmean_utils.get_param_names_to_merge(
                            input_param_names=list(param_dict.keys()),
                            exclude_param_names_regex=self.config.get("exclude_param_names_regex", []))
                    for param_name in param_names_to_merge:
                        models_to_merge_param_dict[param_name].append(param_dict[param_name])
                    linear_modules_to_merge = regmean_utils.get_modules_to_merge(
                        model=layer_to_merge, include_module_types=self._include_module_type)
                    assert len(linear_modules_to_merge) > 0, "No linear modules to merge"
                    with self.profile("merging models"), self.profile("computing regmean weights"):
                        regmean_weights = self.get_regmean_weights(
                            name, layer_to_merge, batches_input=batches_input_dict[name],
                            linear_modules_to_merge=linear_modules_to_merge)
                        module_subset = regmean_utils.get_param_names_to_merge(
                            input_param_names=list(param_dict.keys()),
                            exclude_param_names_regex=self.exclude_param_names_regex)
                        module_subset = [n.replace(".weight", "").replace(".bias", "") for n in module_subset]
                        module_subset = list(set(module_subset))
                        regmean_weights = {m: regmean_weights[m] for m in module_subset if m in regmean_weights}
                        models_to_merge_regmean_weights_list.append(regmean_weights)
                with self.profile("merging models"):
                    merged_layer_params = core.merging_with_regmean_weights(      # module attribute: interceptable
                        models_to_merge_param_dict=models_to_merge_param_dict,
                        models_to_merge_regmean_weights_list=models_to_merge_regmean_weights_list,
                        reduce_non_diagonal_ratio=self.reduce_non_diagonal_ratio,
                        weight_transpose=self.config.get("weight_transpose", True))
                    merged_params_dict = self.update_merged_params_dict(
                        merged_params_dict=merged_params_dict, new_merged_params=merged_layer_params,
                        layer_idx=layer_idx)
                del models_to_merge_param_dict, models_to_merge_regmean_weights_list, param_dict
                for layers_to_merge in models_to_merge_layers_dict.values():                 # lowmem: free
                    layers_to_merge[layer_idx].to("cpu")
                torch.cuda.empty_cache()
                with self.profile("merging models"), self.profile("forwarding next layer"):
                    if layer_idx < num_layers - 1:
                        backbone_layer.load_state_dict(merged_layer_params, strict=False)
                        batches_output_dict = defaultdict(list)
                        for name in models_to_merge_dict.keys():
                            batches_output_dict[name] = self.layer_batches_forward(backbone_layer, batches_input_dict[name])
                        batches_input_dict = batches_output_dict
            merged_model.load_state_dict(merged_params_dict, strict=False)
        self.print_profile_summary()
        return merged_model


# ------------------------------------------------------------------------------------------------ lowmem2 (2026-10-08)
class RegMeanPPLowMem2(RegMeanPPLowMem):
    """RegMeanPPLowMem with host memory independent of the number of experts (so 50 / 100 L/14 experts fit a 188 GB
    L40S node): (a) no expert model is held - layer i of each expert is built on demand from a copy of the merged
    model's layer i plus that expert's own tensors read from its model.safetensors (exactly the fp32 weights
    CLIPVisionModel.from_pretrained loads); (b) each task's next-layer inputs replace its current inputs as soon as
    they are computed (tasks are independent) instead of keeping both sets for all tasks. Same ops on the same devices
    in the same order -> bitwise equal to the native run (check_lowmem.py)."""

    def _read(self, name, prefix):
        from pathlib import Path
        from safetensors import safe_open
        f_path = str(Path(str(self.modelpool._models[name])) / "model.safetensors")
        with safe_open(f_path, "pt") as f:
            return {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}

    def run(self, modelpool: BaseModelPool, **kwargs):
        import copy
        regmean_utils = core.regmean_utils
        if not isinstance(modelpool, BaseModelPool):
            modelpool = BaseModelPool(modelpool)
        self.modelpool = modelpool
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        names = list(modelpool.model_names)
        # the native run loads every expert first (modelpool.named_models()); HF model construction draws from the
        # global torch RNG, which the shuffled train DataLoaders below use next -> load and drop each expert in the
        # same order so the RNG state, hence the sampled RegMean++ images, are identical (one model in RAM at a time)
        for name in names:
            _m = modelpool.load_model(name)
            del _m
        self.on_regmean_start()
        merged_model = modelpool.load_pretrained_model().to(device)
        merged_params_dict = {}
        emb = defaultdict(list)                                    # = native merge_embedding_layer, on the GPU
        for name in names:
            for prefix in ("vision_model.embeddings.", "vision_model.pre_layrnorm."):
                for k, v in self._read(name, prefix).items():
                    emb[prefix + k].append(v.to(device))
        merged_model.load_state_dict({k: torch.stack(v).mean(dim=0) for k, v in emb.items()}, strict=False)
        del emb
        with torch.no_grad():
            with self.profile("merging models"), self.profile("computing first layer input"):
                batches_input_dict = defaultdict(list)
                for name in tqdm(names, desc="computing input for first layer"):
                    dataset = modelpool.load_train_dataset(name)
                    batches_input_dict[name] = self.get_input_for_first_layer(merged_model, dataset)
            backbone_layers = self.get_layers(merged_model)
            num_layers = len(backbone_layers)
            param_names_to_merge = None
            for layer_idx, backbone_layer in tqdm(enumerate(backbone_layers), desc="merging layers", total=num_layers):
                models_to_merge_param_dict = defaultdict(list)
                models_to_merge_regmean_weights_list = []
                for name in names:
                    layer_to_merge = copy.deepcopy(backbone_layer)
                    layer_to_merge.load_state_dict(self._read(name, f"vision_model.encoder.layers.{layer_idx}."), strict=True)
                    layer_to_merge = layer_to_merge.to(device)
                    param_dict = layer_to_merge.state_dict()
                    if param_names_to_merge is None:
                        param_names_to_merge = regmean_utils.get_param_names_to_merge(
                            input_param_names=list(param_dict.keys()),
                            exclude_param_names_regex=self.config.get("exclude_param_names_regex", []))
                    for param_name in param_names_to_merge:
                        models_to_merge_param_dict[param_name].append(param_dict[param_name])
                    linear_modules_to_merge = regmean_utils.get_modules_to_merge(
                        model=layer_to_merge, include_module_types=self._include_module_type)
                    assert len(linear_modules_to_merge) > 0, "No linear modules to merge"
                    with self.profile("merging models"), self.profile("computing regmean weights"):
                        regmean_weights = self.get_regmean_weights(
                            name, layer_to_merge, batches_input=batches_input_dict[name],
                            linear_modules_to_merge=linear_modules_to_merge)
                        module_subset = regmean_utils.get_param_names_to_merge(
                            input_param_names=list(param_dict.keys()),
                            exclude_param_names_regex=self.exclude_param_names_regex)
                        module_subset = [n.replace(".weight", "").replace(".bias", "") for n in module_subset]
                        module_subset = list(set(module_subset))
                        regmean_weights = {m: regmean_weights[m] for m in module_subset if m in regmean_weights}
                        models_to_merge_regmean_weights_list.append(regmean_weights)
                    del layer_to_merge
                with self.profile("merging models"):
                    merged_layer_params = core.merging_with_regmean_weights(
                        models_to_merge_param_dict=models_to_merge_param_dict,
                        models_to_merge_regmean_weights_list=models_to_merge_regmean_weights_list,
                        reduce_non_diagonal_ratio=self.reduce_non_diagonal_ratio,
                        weight_transpose=self.config.get("weight_transpose", True))
                    merged_params_dict = self.update_merged_params_dict(
                        merged_params_dict=merged_params_dict, new_merged_params=merged_layer_params,
                        layer_idx=layer_idx)
                del models_to_merge_param_dict, models_to_merge_regmean_weights_list, param_dict
                torch.cuda.empty_cache()
                with self.profile("merging models"), self.profile("forwarding next layer"):
                    if layer_idx < num_layers - 1:
                        backbone_layer.load_state_dict(merged_layer_params, strict=False)
                        for name in names:                                 # in place, task by task
                            batches_input_dict[name] = self.layer_batches_forward(backbone_layer, batches_input_dict[name])
            merged_model.load_state_dict(merged_params_dict, strict=False)
        self.print_profile_summary()
        return merged_model
