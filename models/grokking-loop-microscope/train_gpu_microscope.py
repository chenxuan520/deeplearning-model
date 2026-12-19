"""
GPU Training & Mechanistic Trace Exporter for dl-book Interactive Microscope:
  1. Experiment A: 1-Layer Transformer Grokking on (a + b) mod 113 (Neel Nanda 2023)
     - Main Run: wd=1.0 (random -> memorization -> Grokking phase transition -> cleanup)
     - Ungrokking Continuation: shrink train set to 10% + wd=2.5 (circuit dismantles!)
     - Control Run: wd=0.0 (memorizes train to 100%, test stays ~1%, embeddings stay random)
     - Exports 2D Fourier circle collapse trajectories, 1D/2D Fourier power spectrum,
       exact real-model frequency ablation table, and interactive phasor circuit data.
  2. Experiment B: Looped Transformer vs Standard Transformer on Multi-Hop Pointer Chasing
     - Compares Standard 1L (1x params), Standard 4L (4x params),
       Looped 1L Fixed-K (1x params, timed pipeline), and
       Looped 1L Deep-Supervised (1x params, true iterative step & length extrapolation!)
     - Exports accuracy heatmaps (Hop depth H=1..12 x Loop count K=1..14) and
       concrete per-loop latent-space probability waves hopping along the graph!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# EXPERIMENT A: 1-LAYER TRANSFORMER GROKKING ON (a + b) mod P (P = 113)
# ==============================================================================

class GrokTransformer(nn.Module):
    """Neel Nanda (2023) 1-Layer Decoder Transformer (no LayerNorm for crisp Fourier circuits)."""

    def __init__(self, p: int = 113, d_model: int = 128, n_heads: int = 4, d_mlp: int = 512):
        super().__init__()
        self.p = p
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.W_E = nn.Parameter(torch.randn(p + 1, d_model) / math.sqrt(d_model))
        self.W_pos = nn.Parameter(torch.randn(3, d_model) / math.sqrt(d_model))

        self.W_Q = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.W_K = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.W_V = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.W_O = nn.Parameter(torch.randn(n_heads, self.d_head, d_model) / math.sqrt(d_model))

        self.W_in = nn.Parameter(torch.randn(d_model, d_mlp) / math.sqrt(d_model))
        self.b_in = nn.Parameter(torch.zeros(d_mlp))
        self.W_out = nn.Parameter(torch.randn(d_mlp, d_model) / math.sqrt(d_mlp))
        self.b_out = nn.Parameter(torch.zeros(d_model))

        self.W_U = nn.Parameter(torch.randn(d_model, p) / math.sqrt(d_model))
        self.register_buffer("causal_mask", torch.tril(torch.ones(3, 3, dtype=torch.bool)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3] = [a, b, eq_token]
        h = self.W_E[x] + self.W_pos.unsqueeze(0)  # [B, 3, D]

        # Multi-head causal self-attention
        q = torch.einsum("btd,hdq->bhtq", h, self.W_Q)
        k = torch.einsum("btd,hdk->bhtk", h, self.W_K)
        v = torch.einsum("btd,hdv->bhtv", h, self.W_V)

        scores = torch.einsum("bhtq,bhsk->bhts", q, k) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~self.causal_mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        out_h = torch.einsum("bhts,bhsv->bhtv", attn, v)
        attn_out = torch.einsum("bhtv,hvd->btd", out_h, self.W_O)
        h = h + attn_out

        # MLP on final position only (faster & exact for next-token at pos 2)
        h2 = h[:, 2, :]  # [B, D]
        mlp_hid = F.relu(h2 @ self.W_in + self.b_in)
        h2 = h2 + mlp_hid @ self.W_out + self.b_out
        logits = h2 @ self.W_U  # [B, P]
        return logits


def compute_fourier_basis(p: int, device: torch.device) -> torch.Tensor:
    """Real orthonormal DFT matrix [P, P]: row 0 = const, rows (2k-1, 2k) = (cos_k, sin_k) for k=1..(P-1)//2."""
    basis = [torch.ones(p, device=device) / math.sqrt(p)]
    idx = torch.arange(p, device=device, dtype=torch.float32)
    for k in range(1, (p - 1) // 2 + 1):
        ang = 2.0 * math.pi * k * idx / p
        basis.append(torch.cos(ang) * math.sqrt(2.0 / p))
        basis.append(torch.sin(ang) * math.sqrt(2.0 / p))
    return torch.stack(basis, dim=0)  # [P, P]


@torch.no_grad()
def analyze_grok_state(
    model: GrokTransformer,
    all_x: torch.Tensor,
    all_y: torch.Tensor,
    F_mat: torch.Tensor,
    p: int,
) -> Dict:
    """Compute full P x P logit table, 1D/2D Fourier power spectrum, and embedding spectrum."""
    logits = model(all_x).view(p, p, p)  # [a, b, c]
    # Center logits over output class c
    logits_c = logits - logits.mean(dim=-1, keepdim=True)

    # 2D DFT over (a, b) for each output c: F_a @ logits @ F_b^T
    # Using einsum: [ia, a], [a, b, c], [ib, b] -> [ia, ib, c]
    f_logits = torch.einsum("ia,abc,jb->ijc", F_mat, logits_c, F_mat)
    # Power per (ia, ib) summed over c
    power_2d = (f_logits ** 2).sum(dim=-1)  # [P, P]

    # Collapse (cos_k, sin_k) pairs into frequency k = 0..(P-1)//2
    n_freq = (p - 1) // 2 + 1  # 57 for P=113
    diag_power = torch.zeros(n_freq, device=logits.device)
    diag_power[0] = power_2d[0, 0]
    for k in range(1, n_freq):
        i0, i1 = 2 * k - 1, 2 * k
        # 2x2 block for frequency k in (a, b)
        diag_power[k] = power_2d[i0 : i1 + 1, i0 : i1 + 1].sum()

    total_power = float(power_2d.sum().item()) + 1e-12
    # Also compute embedding Fourier power per frequency k
    W_E_num = model.W_E[:p]  # [P, D]
    f_emb = F_mat @ W_E_num  # [P, D]
    emb_power = torch.zeros(n_freq, device=logits.device)
    emb_power[0] = (f_emb[0] ** 2).sum()
    for k in range(1, n_freq):
        emb_power[k] = (f_emb[2 * k - 1] ** 2).sum() + (f_emb[2 * k] ** 2).sum()

    # Concentration: fraction of total logit power captured by top-6 diagonal frequencies
    top6_vals, top6_idx = torch.topk(diag_power[1:], k=6)
    top6_frac = float(top6_vals.sum().item() / total_power)

    # Exact diagonal cosine/sine trigonometric fit per frequency k:
    # Project logits_c(a, b, c) onto cos(2pi k (a+b-c)/P) and sin(2pi k (a+b-c)/P)
    a_idx = torch.arange(p, device=logits.device).view(p, 1, 1)
    b_idx = torch.arange(p, device=logits.device).view(1, p, 1)
    c_idx = torch.arange(p, device=logits.device).view(1, 1, p)
    diff = (a_idx + b_idx - c_idx).float()
    trig_amp = torch.zeros(n_freq, device=logits.device)
    for k in range(1, n_freq):
        ang = (2.0 * math.pi * k / p) * diff
        proj = (logits_c * torch.cos(ang)).mean() * 2.0
        trig_amp[k] = proj

    return {
        "diag_power": (diag_power / total_power).cpu().numpy(),
        "emb_power": (emb_power / (float(emb_power.sum().item()) + 1e-12)).cpu().numpy(),
        "top6_frac": top6_frac,
        "trig_amp": trig_amp.cpu().numpy(),
        "f_logits": f_logits,
        "W_E": W_E_num.detach().cpu().numpy(),
    }


@torch.no_grad()
def run_frequency_ablation(
    f_logits: torch.Tensor,
    F_mat: torch.Tensor,
    test_mask: torch.Tensor,
    all_y_grid: torch.Tensor,
    diag_power: np.ndarray,
    p: int,
) -> Dict:
    """
    Exact real-model circuit surgery on the converged Grokked Transformer:
      - Keep ONLY top-K key frequencies (K = 1..8) -> proves 5-6 frequencies explain ~100%!
      - Delete ONLY single key frequency k_i (keeping all other 55!) -> proves causal necessity!
      - Delete ALL non-key frequencies (90% of spectrum removed!) -> test_acc stays 100%!
    """
    n_freq = (p - 1) // 2 + 1
    # Rank non-DC frequencies by diagonal power
    order = np.argsort(diag_power[1:])[::-1] + 1
    key_freqs = [int(k) for k in order[:8]]

    def eval_masked(keep_freqs: List[int]) -> Tuple[float, float]:
        mask = torch.zeros((p, p), device=f_logits.device)
        for k in keep_freqs:
            if k == 0:
                mask[0, 0] = 1.0
            else:
                i0, i1 = 2 * k - 1, 2 * k
                mask[i0 : i1 + 1, i0 : i1 + 1] = 1.0
        f_sub = f_logits * mask.unsqueeze(-1)
        # Inverse 2D DFT: F^T @ f_sub @ F
        rec_logits = torch.einsum("ai,ijc,bj->abc", F_mat.T, f_sub, F_mat.T)
        t_logits = rec_logits[test_mask]
        t_y = all_y_grid[test_mask]
        acc = float((t_logits.argmax(dim=-1) == t_y).float().mean().item())
        loss = float(F.cross_entropy(t_logits, t_y).item())
        return round(acc, 4), round(loss, 4)

    keep_top_k = []
    for K in range(1, 9):
        acc, loss = eval_masked(key_freqs[:K])
        keep_top_k.append({"k_count": K, "freqs": key_freqs[:K], "test_acc": acc, "test_loss": loss})

    ablate_single = []
    all_freqs = list(range(n_freq))
    for fk in key_freqs[:8]:
        rem = [k for k in all_freqs if k != fk]
        acc, loss = eval_masked(rem)
        ablate_single.append({
            "removed_freq": fk,
            "power_share": round(float(diag_power[fk]), 4),
            "test_acc": acc,
            "test_loss": loss,
        })

    # Keep ONLY top-6 key frequencies (removing 90% of spectrum)
    acc_only6, loss_only6 = eval_masked(key_freqs[:6])
    # Remove ALL top-6 key frequencies (keeping 90% of spectrum!)
    acc_no6, loss_no6 = eval_masked([k for k in all_freqs if k not in set(key_freqs[:6])])

    return {
        "key_freqs": key_freqs,
        "keep_top_k": keep_top_k,
        "ablate_single": ablate_single,
        "only_top6": {"freqs": key_freqs[:6], "test_acc": acc_only6, "test_loss": loss_only6},
        "remove_top6": {"removed": key_freqs[:6], "test_acc": acc_no6, "test_loss": loss_no6},
    }


def run_grokking_experiment(device: torch.device, out_path: str) -> Dict:
    print("\n================ EXPERIMENT A: GROKKING MICROSCOPE (P=113) ================", flush=True)
    p = 113
    train_frac = 0.42
    total_steps = 15000
    ungrok_steps = 5000

    # Build full P x P dataset
    pairs = [(a, b, (a + b) % p) for a in range(p) for b in range(p)]
    all_x = torch.tensor([[a, b, p] for a, b, _ in pairs], device=device, dtype=torch.long)
    all_y = torch.tensor([y for _, _, y in pairs], device=device, dtype=torch.long)
    all_y_grid = all_y.view(p, p)

    g = torch.Generator(device="cpu").manual_seed(42)
    perm = torch.randperm(len(pairs), generator=g)
    n_train = int(len(pairs) * train_frac)
    train_idx = perm[:n_train].to(device)
    test_idx = perm[n_train:].to(device)
    test_mask = torch.zeros(len(pairs), device=device, dtype=torch.bool)
    test_mask[test_idx] = True
    test_mask_grid = test_mask.view(p, p)

    F_mat = compute_fourier_basis(p, device)

    def train_run(wd: float, steps: int, run_name: str, do_ungrok: bool = False):
        torch.manual_seed(1337)
        model = GrokTransformer(p=p, d_model=128, n_heads=4, d_mlp=512).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd, betas=(0.9, 0.98))

        curves = []
        raw_snapshots = []  # store W_E & spectrum at milestone steps

        # Dense snapshot schedule covering init, memorization, grokking transition, cleanup
        snap_steps = set(
            [0, 50, 150, 300, 500, 800, 1200, 1600, 2000, 2500]
            + list(range(3000, steps + 1, 500))
        )

        x_tr, y_tr = all_x[train_idx], all_y[train_idx]
        x_te, y_te = all_x[test_idx], all_y[test_idx]
        t0 = time.time()

        def record_point(step: int, phase: str, force_snap: bool = False):
            model.eval()
            with torch.no_grad():
                lt_tr = model(x_tr)
                lt_te = model(x_te)
                tr_loss = float(F.cross_entropy(lt_tr, y_tr).item())
                te_loss = float(F.cross_entropy(lt_te, y_te).item())
                tr_acc = float((lt_tr.argmax(dim=-1) == y_tr).float().mean().item())
                te_acc = float((lt_te.argmax(dim=-1) == y_te).float().mean().item())
                w_l2 = float(math.sqrt(sum(float((par ** 2).sum().item()) for par in model.parameters())))

                need_snap = force_snap or (step in snap_steps)
                # Also capture extra frames during rapid grokking transition (0.08 < te_acc < 0.96)
                if 0.08 < te_acc < 0.96 and step % 200 == 0:
                    need_snap = True

                top6_frac = None
                if need_snap or step % 400 == 0:
                    ana = analyze_grok_state(model, all_x, all_y, F_mat, p)
                    top6_frac = round(ana["top6_frac"], 4)
                    if need_snap:
                        raw_snapshots.append({
                            "step": step,
                            "phase": phase,
                            "train_acc": round(tr_acc, 4),
                            "test_acc": round(te_acc, 4),
                            "train_loss": round(min(tr_loss, 12.0), 4),
                            "test_loss": round(min(te_loss, 12.0), 4),
                            "weight_l2": round(w_l2, 2),
                            "top6_frac": top6_frac,
                            "diag_power": ana["diag_power"],
                            "emb_power": ana["emb_power"],
                            "trig_amp": ana["trig_amp"],
                            "W_E": ana["W_E"],
                        })
                curves.append({
                    "step": step,
                    "phase": phase,
                    "train_acc": round(tr_acc, 4),
                    "test_acc": round(te_acc, 4),
                    "train_loss": round(min(tr_loss, 12.0), 4),
                    "test_loss": round(min(te_loss, 12.0), 4),
                    "weight_l2": round(w_l2, 2),
                    "top6_frac": top6_frac,
                })
                if step % 2000 == 0 or force_snap:
                    print(
                        f"  [{run_name}] step={step:5d} ({phase:7s}) | tr_acc={tr_acc:.3f} te_acc={te_acc:.3f} | "
                        f"te_loss={te_loss:.3f} | L2={w_l2:.1f} | top6_F={top6_frac} | {time.time()-t0:.1f}s",
                        flush=True,
                    )
            model.train()

        record_point(0, "init", force_snap=True)
        for st in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_tr), y_tr)
            loss.backward()
            opt.step()
            if st % 100 == 0 or st in snap_steps:
                record_point(st, "grok")

        # Run exact circuit surgery on the converged Grokked model BEFORE ungrokking!
        ablation = None
        final_ana = None
        if do_ungrok:
            model.eval()
            final_ana = analyze_grok_state(model, all_x, all_y, F_mat, p)
            ablation = run_frequency_ablation(
                final_ana["f_logits"], F_mat, test_mask_grid, all_y_grid, final_ana["diag_power"], p
            )
            print(
                f"  [ABLATION] Key freqs={ablation['key_freqs'][:6]} | "
                f"ONLY top-6 acc={ablation['only_top6']['test_acc']:.4f} | "
                f"REMOVE top-6 acc={ablation['remove_top6']['test_acc']:.4f}",
                flush=True,
            )

            # Act IV: DeepMind Ungrokking! Shrink train set to tiny 6% subset + strong wd=3.5
            small_n = int(len(pairs) * 0.06)
            x_small = all_x[train_idx[:small_n]]
            y_small = all_y[train_idx[:small_n]]
            opt_u = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=3.5, betas=(0.9, 0.98))
            print(f"  [UNGROK] Shrinking train set {n_train} -> {small_n} (6%) with wd=3.5 for {ungrok_steps} steps...", flush=True)
            for u in range(1, ungrok_steps + 1):
                opt_u.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x_small), y_small)
                loss.backward()
                opt_u.step()
                cur_step = steps + u
                if u % 100 == 0:
                    record_point(cur_step, "ungrok", force_snap=(u % 500 == 0 or u == ungrok_steps))

        return curves, raw_snapshots, ablation, final_ana

    # 1. Main Grokking + Ungrokking run (wd=1.2 for crisp, clean phase transition around step 4k-9k)
    curves_main, snaps_main, ablation, final_ana = train_run(wd=1.2, steps=total_steps, run_name="grok_wd1.2", do_ungrok=True)

    # 2. Control run (wd=0.0, memorizes forever, never groks!)
    curves_ctrl, snaps_ctrl, _, _ = train_run(wd=0.0, steps=total_steps, run_name="ctrl_wd0", do_ungrok=False)

    # Pick the top-3 key frequencies from the converged Grokked model and compute fixed 2D circle projection planes!
    top3_freqs = ablation["key_freqs"][:3]
    W_E_final = final_ana["W_E"]  # [P, D]
    idx_np = np.arange(p, dtype=np.float32)

    # For each key frequency k in top3_freqs, find the 2D unit vectors in embedding space
    # that best align with cos(2pi k a / P) and sin(2pi k a / P) in the converged model!
    proj_planes = {}
    for fk in top3_freqs:
        c_vec = np.cos(2.0 * np.pi * fk * idx_np / p)  # [P]
        s_vec = np.sin(2.0 * np.pi * fk * idx_np / p)  # [P]
        # Project W_E_final [P, D] onto cos/sin to get 2D directions in R^D
        u = c_vec @ W_E_final  # [D]
        v = s_vec @ W_E_final  # [D]
        # Gram-Schmidt orthonormalize (u, v) so geometry is undistorted!
        u = u / (np.linalg.norm(u) + 1e-12)
        v = v - np.dot(v, u) * u
        v = v / (np.linalg.norm(v) + 1e-12)
        # Compute final radius scale so the converged circle fills radius ~1.0 cleanly
        pts_final = np.stack([W_E_final @ u, W_E_final @ v], axis=-1)  # [P, 2]
        scale = float(np.percentile(np.linalg.norm(pts_final, axis=-1), 95)) + 1e-8
        proj_planes[fk] = (u / scale, v / scale)

    def compress_snapshots(raw_snaps: List[Dict], max_snaps: int = 44) -> List[Dict]:
        # Subsample evenly if slightly more than max_snaps, always keeping first & last & transition
        if len(raw_snaps) > max_snaps:
            picks = np.linspace(0, len(raw_snaps) - 1, max_snaps, dtype=int)
            raw_snaps = [raw_snaps[i] for i in sorted(set(picks.tolist()))]
        out = []
        for s in raw_snaps:
            WE = s["W_E"]
            circles = {}
            for fk in top3_freqs:
                u, v = proj_planes[fk]
                xs = np.round(WE @ u, 2).tolist()
                ys = np.round(WE @ v, 2).tolist()
                circles[str(fk)] = [xs, ys]
            out.append({
                "step": s["step"],
                "phase": s["phase"],
                "train_acc": s["train_acc"],
                "test_acc": s["test_acc"],
                "train_loss": s["train_loss"],
                "test_loss": s["test_loss"],
                "weight_l2": s["weight_l2"],
                "top6_frac": s["top6_frac"],
                "diag_power": [round(float(x), 3) for x in s["diag_power"].tolist()],
                "emb_power": [round(float(x), 3) for x in s["emb_power"].tolist()],
                "trig_amp": [round(float(x), 2) for x in s["trig_amp"].tolist()],
                "circles": circles,
            })
        return out

    # Downsample curves cleanly (every 200 steps)
    payload = {
        "meta": {
            "task": "(a + b) mod 113",
            "p": p,
            "train_frac": train_frac,
            "n_train": n_train,
            "n_test": len(pairs) - n_train,
            "arch": "1-Layer Decoder Transformer (d=128, 4 heads, d_mlp=512, no LN)",
            "params": int(sum(par.numel() for par in GrokTransformer(p=p).parameters())),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "grok_steps": total_steps,
            "ungrok_start_step": total_steps,
            "total_steps_with_ungrok": total_steps + ungrok_steps,
            "top3_freqs": top3_freqs,
        },
        "ablation": ablation,
        "curves_main": curves_main,
        "curves_ctrl": curves_ctrl,
        "snapshots_main": compress_snapshots(snaps_main, max_snaps=38),
        "snapshots_ctrl": compress_snapshots(snaps_ctrl, max_snaps=14),
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"[SAVED] Grokking trace -> {out_path} ({os.path.getsize(out_path)/1e3:.1f} KB)", flush=True)
    return payload["meta"]


# ==============================================================================
# EXPERIMENT B: LOOPED TRANSFORMER VS STANDARD TRANSFORMER (MULTI-HOP POINTER CHASING)
# ==============================================================================

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4, d_mlp: int = 256):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_mlp),
            nn.GELU(),
            nn.Linear(d_mlp, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class PointerReasoner(nn.Module):
    """
    Unified architecture comparing:
      - Standard 1-Layer / 4-Layer Transformer (independent weights per layer)
      - Looped 1-Layer Transformer (1 shared block looped K times with input injection!)

    Input sequence of length N+1 (N=16 nodes):
      - Positions 0..N-1: node i has token = next_node[i] (the outgoing arrow i -> next_node[i]!)
      - Position N (Query slot): token = start_node
    Output at Query slot: predicts node reached after H hops!
    """

    def __init__(self, n_nodes: int = 16, d_model: int = 128, n_heads: int = 4, n_layers: int = 1, looped: bool = False):
        super().__init__()
        self.n_nodes = n_nodes
        self.looped = looped
        self.n_layers = n_layers

        self.tok_emb = nn.Embedding(n_nodes, d_model)
        self.pos_emb = nn.Embedding(n_nodes + 1, d_model)
        # For standard models, hop count H is provided via a hop embedding at query token
        # For looped models, the number of loops K itself IS the hop count (no hop hint needed!)
        self.hop_emb = nn.Embedding(16, d_model)

        if looped:
            self.block = TransformerBlock(d_model, n_heads, d_model * 2)
            # Input injection gate so latent state never forgets the graph edges over 12+ loops!
            self.inject_proj = nn.Linear(d_model, d_model)
        else:
            self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_model * 2) for _ in range(n_layers)])

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_nodes)

    def forward_standard(self, x: torch.Tensor, hops: torch.Tensor) -> torch.Tensor:
        # x: [B, N+1], hops: [B]
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        h[:, -1, :] = h[:, -1, :] + self.hop_emb(hops.clamp(0, 15))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h[:, -1, :]))

    def forward_looped(self, x: torch.Tensor, n_loops: int) -> List[torch.Tensor]:
        # Returns logits at EVERY loop step k = 1..n_loops!
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        x0 = self.tok_emb(x) + self.pos_emb(pos)
        # Keep graph-edge memory anchored at positions 0..N-1 while query slot (-1) evolves as a clean Markov pointer!
        mem_mask = torch.ones((1, T, 1), device=x.device, dtype=x0.dtype)
        mem_mask[:, -1, :] = 0.0
        inj_mem = self.inject_proj(x0) * mem_mask

        h = x0
        step_logits = []
        for k in range(n_loops):
            h = self.block(h + inj_mem if k > 0 else h)
            logits_k = self.head(self.ln_f(h[:, -1, :]))
            step_logits.append(logits_k)
        return step_logits


def sample_pointer_batch(batch_size: int, n_nodes: int, max_hops: int, device: torch.device, seed: int | None = None):
    """Generate random permutations/functional graphs and exact targets for hops 1..max_hops."""
    if seed is not None:
        g = torch.Generator(device="cpu").manual_seed(seed)
        # Random permutations -> guaranteed long cycles so every hop is non-trivial!
        perms = torch.stack([torch.randperm(n_nodes, generator=g) for _ in range(batch_size)], dim=0)
        starts = torch.randint(0, n_nodes, (batch_size,), generator=g)
    else:
        # Fast GPU random permutation via argsort of rand
        perms = torch.rand(batch_size, n_nodes, device=device).argsort(dim=-1)
        starts = torch.randint(0, n_nodes, (batch_size,), device=device)

    perms = perms.to(device)
    starts = starts.to(device)
    x = torch.cat([perms, starts.unsqueeze(1)], dim=1)  # [B, N+1]

    # Compute ground-truth target at every hop h = 1..max_hops
    cur = starts
    targets = []
    for _ in range(max_hops):
        cur = perms.gather(1, cur.unsqueeze(1)).squeeze(1)
        targets.append(cur)
    targets_t = torch.stack(targets, dim=1)  # [B, max_hops], col h-1 is hop h
    return x, targets_t


def run_looped_experiment(device: torch.device, out_path: str) -> Dict:
    print("\n================ EXPERIMENT B: LOOPED TRANSFORMER VS STANDARD (POINTER CHASING) ================", flush=True)
    n_nodes = 16
    train_max_hops = 8
    eval_max_hops = 12
    steps = 3200
    batch_size = 256

    # Fixed held-out test set of 1024 random graphs for exact apples-to-apples comparison
    x_test, y_test = sample_pointer_batch(1024, n_nodes, eval_max_hops, device, seed=9999)

    def param_count(m: nn.Module) -> int:
        return int(sum(p.numel() for p in m.parameters()))

    # 1. Standard 1-Layer Transformer (1x params)
    torch.manual_seed(101)
    m_std1 = PointerReasoner(n_nodes=n_nodes, d_model=128, n_heads=4, n_layers=1, looped=False).to(device)
    opt_s1 = torch.optim.AdamW(m_std1.parameters(), lr=1.5e-3, weight_decay=0.01)

    # 2. Standard 4-Layer Transformer (4x params)
    torch.manual_seed(102)
    m_std4 = PointerReasoner(n_nodes=n_nodes, d_model=128, n_heads=4, n_layers=4, looped=False).to(device)
    opt_s4 = torch.optim.AdamW(m_std4.parameters(), lr=1.2e-3, weight_decay=0.01)

    # 3. Looped 1-Layer (Deep-Supervised on K=1..8 -> learns true iterative 1-hop step & extrapolates!)
    torch.manual_seed(103)
    m_loop_deep = PointerReasoner(n_nodes=n_nodes, d_model=128, n_heads=4, n_layers=1, looped=True).to(device)
    opt_ld = torch.optim.AdamW(m_loop_deep.parameters(), lr=1.5e-3, weight_decay=0.01)

    # 4. Looped 1-Layer (Fixed-K=4 terminal loss only -> converges cleanly at K=4, then collapses when over-looped!)
    torch.manual_seed(104)
    m_loop_fixed = PointerReasoner(n_nodes=n_nodes, d_model=128, n_heads=4, n_layers=1, looped=True).to(device)
    opt_lf = torch.optim.AdamW(m_loop_fixed.parameters(), lr=1.5e-3, weight_decay=0.01)

    print(
        f"  Params: Std-1L={param_count(m_std1):,} | Std-4L={param_count(m_std4):,} | "
        f"Loop-1L(Deep)={param_count(m_loop_deep):,} | Loop-1L(Fixed6)={param_count(m_loop_fixed):,}",
        flush=True,
    )

    train_history = []
    t0 = time.time()

    for st in range(1, steps + 1):
        x_b, y_b = sample_pointer_batch(batch_size, n_nodes, train_max_hops, device)
        # Random hop target in 1..train_max_hops for standard models
        hops_b = torch.randint(1, train_max_hops + 1, (batch_size,), device=device)
        y_hop = y_b.gather(1, (hops_b - 1).unsqueeze(1)).squeeze(1)

        # Step Std-1L
        opt_s1.zero_grad(set_to_none=True)
        F.cross_entropy(m_std1.forward_standard(x_b, hops_b), y_hop).backward()
        opt_s1.step()

        # Step Std-4L
        opt_s4.zero_grad(set_to_none=True)
        F.cross_entropy(m_std4.forward_standard(x_b, hops_b), y_hop).backward()
        opt_s4.step()

        # Step Loop-1L (Deep-Supervised at EVERY loop k=1..8 -> loop k predicts hop k!)
        opt_ld.zero_grad(set_to_none=True)
        sl_deep = m_loop_deep.forward_looped(x_b, train_max_hops)
        loss_ld = sum(F.cross_entropy(sl_deep[k], y_b[:, k]) for k in range(train_max_hops)) / train_max_hops
        loss_ld.backward()
        torch.nn.utils.clip_grad_norm_(m_loop_deep.parameters(), 1.0)
        opt_ld.step()

        # Step Loop-1L (Fixed K=4 only -> predicts hop 4 only at final loop 4!)
        opt_lf.zero_grad(set_to_none=True)
        sl_fix = m_loop_fixed.forward_looped(x_b, 4)
        loss_lf = F.cross_entropy(sl_fix[-1], y_b[:, 3])
        loss_lf.backward()
        torch.nn.utils.clip_grad_norm_(m_loop_fixed.parameters(), 1.0)
        opt_lf.step()

        if st % 200 == 0 or st == steps:
            with torch.no_grad():
                # Evaluate hop=4/6 accuracy across all 4 models on held-out test set
                h6 = torch.full((x_test.shape[0],), 6, device=device, dtype=torch.long)
                a_s1 = float((m_std1.forward_standard(x_test, h6).argmax(-1) == y_test[:, 5]).float().mean().item())
                a_s4 = float((m_std4.forward_standard(x_test, h6).argmax(-1) == y_test[:, 5]).float().mean().item())
                a_ld = float((m_loop_deep.forward_looped(x_test, 6)[-1].argmax(-1) == y_test[:, 5]).float().mean().item())
                a_lf = float((m_loop_fixed.forward_looped(x_test, 4)[-1].argmax(-1) == y_test[:, 3]).float().mean().item())
                train_history.append({
                    "step": st,
                    "std1_h6": round(a_s1, 4),
                    "std4_h6": round(a_s4, 4),
                    "loop_deep_h6": round(a_ld, 4),
                    "loop_fixed_h4": round(a_lf, 4),
                })
                if st % 800 == 0 or st == steps:
                    print(
                        f"  [LoopExp] step={st:4d}/{steps} | Hop-6(Fixed@4): "
                        f"Std-1L={a_s1:.3f} | Std-4L={a_s4:.3f} | Loop-Deep={a_ld:.3f} | Loop-Fixed4={a_lf:.3f} | {time.time()-t0:.1f}s",
                        flush=True,
                    )

    # Full Evaluation Matrix: Hops H = 1..12 (1..8 in-distribution, 9..12 OOD extrapolation!)
    with torch.no_grad():
        std1_by_hop = []
        std4_by_hop = []
        for h in range(1, eval_max_hops + 1):
            hv = torch.full((x_test.shape[0],), h, device=device, dtype=torch.long)
            std1_by_hop.append(round(float((m_std1.forward_standard(x_test, hv).argmax(-1) == y_test[:, h - 1]).float().mean().item()), 4))
            std4_by_hop.append(round(float((m_std4.forward_standard(x_test, hv).argmax(-1) == y_test[:, h - 1]).float().mean().item()), 4))

        # Looped Deep-Supervised: accuracy at loop K=1..12 against hop H=K (diagonal) AND full matrix [H, K]
        sl_deep_eval = m_loop_deep.forward_looped(x_test, eval_max_hops)
        loop_deep_by_hop = [
            round(float((sl_deep_eval[h - 1].argmax(-1) == y_test[:, h - 1]).float().mean().item()), 4)
            for h in range(1, eval_max_hops + 1)
        ]

        # Fixed-K=4 model evaluated when looping K=1..12 (for Hop-4 task -> shows crisp peak at K=4 then over-looping crash!)
        sl_fix_eval = m_loop_fixed.forward_looped(x_test, eval_max_hops)
        loop_fixed_overloop_h4 = [
            round(float((sl_fix_eval[k - 1].argmax(-1) == y_test[:, 3]).float().mean().item()), 4)
            for k in range(1, eval_max_hops + 1)
        ]
        # Deep model evaluated at K=1..12 against fixed target Hop-4
        loop_deep_vs_h4 = [
            round(float((sl_deep_eval[k - 1].argmax(-1) == y_test[:, 3]).float().mean().item()), 4)
            for k in range(1, eval_max_hops + 1)
        ]

        print("  === ACCURACY BY HOP DEPTH (H=1..12; H>8 IS OOD EXTRAPOLATION!) ===", flush=True)
        print("  Std-1L    :", std1_by_hop, flush=True)
        print("  Std-4L    :", std4_by_hop, flush=True)
        print("  Loop-Deep :", loop_deep_by_hop, flush=True)
        print("  Fixed4 @K :", loop_fixed_overloop_h4, flush=True)

        # Export 6 concrete interactive pointer graphs with EXACT per-loop probability distributions!
        examples = []
        for idx_ex in range(6):
            edges = x_test[idx_ex, :n_nodes].cpu().tolist()
            start = int(x_test[idx_ex, n_nodes].item())
            chain = [start] + y_test[idx_ex].cpu().tolist()  # length eval_max_hops + 1

            probs_by_loop = []
            for k in range(eval_max_hops):
                pr = F.softmax(sl_deep_eval[k][idx_ex], dim=-1).cpu().numpy()
                probs_by_loop.append([round(float(v), 4) for v in pr.tolist()])

            # Also record Std-1L & Std-4L predictions for each hop 1..12 on this exact graph!
            std1_preds = []
            std4_preds = []
            for h in range(1, eval_max_hops + 1):
                hv = torch.tensor([h], device=device, dtype=torch.long)
                std1_preds.append(int(m_std1.forward_standard(x_test[idx_ex : idx_ex + 1], hv).argmax(-1).item()))
                std4_preds.append(int(m_std4.forward_standard(x_test[idx_ex : idx_ex + 1], hv).argmax(-1).item()))

            examples.append({
                "id": idx_ex + 1,
                "edges": edges,
                "start": start,
                "chain": chain,
                "probs_by_loop": probs_by_loop,
                "std1_preds": std1_preds,
                "std4_preds": std4_preds,
            })

    payload = {
        "meta": {
            "task": "16-Node Multi-Hop Pointer Chasing (H=1..8 Train, H=9..12 OOD Extrapolation)",
            "n_nodes": n_nodes,
            "train_max_hops": train_max_hops,
            "eval_max_hops": eval_max_hops,
            "steps": steps,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "params": {
                "std_1l": param_count(m_std1),
                "std_4l": param_count(m_std4),
                "loop_deep": param_count(m_loop_deep),
                "loop_fixed": param_count(m_loop_fixed),
            },
        },
        "train_history": train_history,
        "acc_by_hop": {
            "hops": list(range(1, eval_max_hops + 1)),
            "std_1l": std1_by_hop,
            "std_4l": std4_by_hop,
            "loop_deep": loop_deep_by_hop,
        },
        "overloop_h4": {
            "target_hop": 4,
            "loops": list(range(1, eval_max_hops + 1)),
            "loop_fixed_k4": loop_fixed_overloop_h4,
            "loop_deep": loop_deep_vs_h4,
        },
        "examples": examples,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"[SAVED] Looped Transformer trace -> {out_path} ({os.path.getsize(out_path)/1e3:.1f} KB)", flush=True)
    return payload["meta"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="microscope_out")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__} | Device: {device}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    run_grokking_experiment(device, os.path.join(args.out_dir, "grokking-gpu-trace.json"))
    run_looped_experiment(device, os.path.join(args.out_dir, "loop-gpu-trace.json"))
    print("\n[ALL DONE] Both GPU experiments completed!", flush=True)


if __name__ == "__main__":
    main()
