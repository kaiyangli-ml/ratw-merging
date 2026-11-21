"""ReForge (original ReForge implementation, link withheld for anonymity) on HF CLIP ViT-L/14.

1. Reference implementations copied verbatim (sum inner loss only) from vit/src/utils/anchor_utils.py:
   get_redundant_task_vector_matrix_closed_form (ReForge DF) and get_closed_form_merge_mixed (ReForge DA). Used to check
   the precomputed form below; the BO itself uses the precomputed form.
2. Precision: the Gram sums and the solves run in float64 (inputs are the float32 task vectors), then the result is cast
   back to float32. The original code solves in float32; with TF32 matmuls enabled (as in this benchmark's evaluation)
   the float32 solve loses ~1e-3 relative accuracy at lambda = 1e-3 (ill-conditioned), float64 removes that noise.
   The check compares against the verbatim functions run in float64 on the same inputs.
3. Precomputed form: in the sum inner loss the closed form is U = (lam I + S_G)^-1-applied (lam M0 + S_VG) with
   S_G = sum_t a_t G_t and S_VG = sum_t a_t V_t G_t, both independent of lam, so they are computed once per module and
   every BO trial only solves; torch.linalg.solve(A.T, B.T).T exactly as in the original.
4. Module mapping HF -> open_clip, as ReForge sees an open_clip ViT:
     attn_in  = concat(q_proj, k_proj, v_proj) weights  (3d x d; the three share one input)  <- attn.in_proj_weight
     attn_out = self_attn.out_proj.weight                                                     <- attn.out_proj.weight
     mlp_fc   = mlp.fc1.weight                                                                <- mlp.c_fc.weight
     mlp_proj = mlp.fc2.weight                                                                <- mlp.c_proj.weight
   segments: ReForge's segment_for_layer with num_layers = 24 -> first 0-7, mid 8-15, last 16-23; the segment scale
   multiplies every parameter of that layer (apply_segment_scales_to_vector scales all resblock keys).
"""
import re

import torch

SEGMENTS = ("first", "mid", "last")
MODULE_TYPES = ("attn_in", "attn_out", "mlp_fc", "mlp_proj")
LAYER_RE = re.compile(r"^encoder\.layers\.(\d+)\.")


# ---------------------------------------------------------------- verbatim reference (sum branch) --------------------
def ref_df(vectors, init_vector=None, l2_lambda=1e-3, eps=1e-12, device="cuda"):
    V = vectors.to(device)
    dtype = V.dtype
    _, out_dim, in_dim = V.shape
    lam = float(l2_lambda)
    if init_vector is None:
        M0 = torch.zeros(out_dim, in_dim, device=device, dtype=dtype)
    else:
        M0 = init_vector.to(device=device, dtype=dtype)
    A = lam * torch.eye(in_dim, device=device, dtype=dtype)
    B = lam * M0.clone()
    for idx in range(V.shape[0]):
        Vt = V[idx]
        Gt = Vt.T @ Vt
        norm2 = torch.sum(Vt * Vt).clamp_min(eps)
        alpha_t = 1.0 / norm2
        A = A + alpha_t * Gt
        B = B + alpha_t * (Vt @ Gt)
    merged = torch.linalg.solve(A.T, B.T).T
    return merged.detach().cpu()


@torch.no_grad()
def ref_da(vectors, sigmas, init_vector, l2_lambda, gamma_mix, device="cuda", eps=1e-12):
    V = vectors.to(device)
    _, out_dim, in_dim = V.shape
    M0 = (init_vector.to(device=device, dtype=V.dtype) if init_vector is not None
          else torch.zeros(out_dim, in_dim, device=device, dtype=V.dtype))
    lam = float(l2_lambda)
    gamma = float(gamma_mix)
    A = lam * torch.eye(in_dim, device=device, dtype=V.dtype)
    B = lam * M0.clone()
    for idx in range(V.shape[0]):
        Vt = V[idx]
        G_df = Vt.T @ Vt
        G_df = G_df / torch.trace(G_df).clamp_min(eps)
        G_act = sigmas[idx].to(device=device, dtype=V.dtype)
        G_act = G_act / torch.trace(G_act).clamp_min(eps)
        Gt = gamma * G_df + (1.0 - gamma) * G_act
        A = A + Gt
        B = B + (Vt @ Gt)
    merged = torch.linalg.solve(A.T, B.T).T
    return merged.detach().cpu()


# ---------------------------------------------------------------- module mapping ----------------------------------------
def segment_of_layer(i, num_layers=24):
    return SEGMENTS[min((int(i) * len(SEGMENTS)) // num_layers, len(SEGMENTS) - 1)]


def modules(num_layers=24):
    """[(module name, module type, layer, [HF keys concatenated along dim 0])]"""
    out = []
    for i in range(num_layers):
        p = f"encoder.layers.{i}."
        out.append((f"{i}.attn_in", "attn_in", i, [p + f"self_attn.{x}_proj.weight" for x in ("q", "k", "v")]))
        out.append((f"{i}.attn_out", "attn_out", i, [p + "self_attn.out_proj.weight"]))
        out.append((f"{i}.mlp_fc", "mlp_fc", i, [p + "mlp.fc1.weight"]))
        out.append((f"{i}.mlp_proj", "mlp_proj", i, [p + "mlp.fc2.weight"]))
    return out


def gram_key(mtype, i):
    """name of the input-activation Gram (regmean_grams.py) of a module"""
    p = f"encoder.layers.{i}."
    return {"attn_in": p + "self_attn.qkv_in", "attn_out": p + "self_attn.out_proj", "mlp_fc": p + "mlp.fc1",
            "mlp_proj": p + "mlp.fc2"}[mtype]


# ---------------------------------------------------------------- precomputed form --------------------------------------
@torch.no_grad()
def precompute(V, mode, sigmas=None, gamma_mix=0.0, eps=1e-12):
    """V: (T, out, in) on device. Returns float64 (S_G, S_VG) with ReForge's per-task weights."""
    V = V.double()
    S_G = torch.zeros(V.shape[2], V.shape[2], device=V.device, dtype=V.dtype)
    S_VG = torch.zeros(V.shape[1], V.shape[2], device=V.device, dtype=V.dtype)
    for t in range(V.shape[0]):
        Vt = V[t]
        if mode == "df":
            Gt = (Vt.T @ Vt) / torch.sum(Vt * Vt).clamp_min(eps)
        else:
            G_df = Vt.T @ Vt
            G_df = G_df / torch.trace(G_df).clamp_min(eps)
            G_act = sigmas[t].to(device=V.device, dtype=V.dtype)
            G_act = G_act / torch.trace(G_act).clamp_min(eps)
            Gt = float(gamma_mix) * G_df + (1.0 - float(gamma_mix)) * G_act
        S_G += Gt
        S_VG += Vt @ Gt
    return S_G, S_VG


@torch.no_grad()
def solve(S_G, S_VG, M0, lam):
    A = lam * torch.eye(S_G.shape[0], device=S_G.device, dtype=S_G.dtype) + S_G
    B = lam * M0.to(S_G.dtype) + S_VG
    return torch.linalg.solve(A.T, B.T).T.float()
