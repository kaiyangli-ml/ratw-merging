"""max |theta_a - theta_b| of two saved state dicts (CPU, float64 per tensor); refined-unit subset reported separately."""
import json, re, sys, resource
import torch
UNIT = re.compile(r"encoder\.layers\.\d+\.(self_attn\.(q|k|v|out)_proj|mlp\.fc[12])\.weight$")
a = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
b = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
assert set(a) == set(b)
worst, wkey, unit, ndiff, n = 0.0, None, 0.0, 0, 0
for k in a:
    if not a[k].is_floating_point():
        assert torch.equal(a[k], b[k]), k; continue
    d = float((a[k].double() - b[k].double()).abs().max()); n += 1
    ndiff += d > 0
    if d > worst: worst, wkey = d, k
    if UNIT.search(k): unit = max(unit, d)
out = {"a": sys.argv[1], "b": sys.argv[2], "max_abs_diff": worst, "argmax_key": wkey, "max_abs_diff_refined_units": unit,
       "float_tensors": n, "tensors_differing": ndiff, "maxrss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
print(json.dumps(out, indent=1))
if len(sys.argv) > 3: open(sys.argv[3], "w").write(json.dumps(out, indent=1) + "\n")
