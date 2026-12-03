"""RAIE (WWW 2026), ported from the official code fengaogao/RAIE @0173dc6, SASRec_RAIE.py, onto this SASRec.

Setting of the paper: after every block the regions are rebuilt from all stored past positions with the default
adapter, the default adapter is trained with early stopping, and each region adapter is trained for 3 epochs.
Differences from the official code: LoRA is added to the merged weights of this SASRec (see below), a region
sample is a target position of a training window, and item rows are residuals on top of the block-0 vectors.
Comments name the official function and lines each part comes from; branches that the paper's runs never
reached were removed, so those parts are shorter than the official ones."""
import copy
import math
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


PARTS = ('q', 'k', 'v', 'out', 'conv1', 'conv2')


class LoRA:
    def __init__(self, model, r=8, alpha=16):
        self.scale = alpha / r
        d = model.hidden_dims
        dev = model.positional_emb.weight.device
        self.ab = {}
        for i in range(len(model.attention_layers)):
            for part in PARTS:
                A = torch.empty(r, d, device=dev)
                nn.init.kaiming_uniform_(A, a=math.sqrt(5))
                self.ab[(i, part)] = (nn.Parameter(A), nn.Parameter(torch.zeros(d, r, device=dev)))   # lora_B = 0

    def parameters(self):
        return [p for ab in self.ab.values() for p in ab]

    def clone(self):
        new = copy.copy(self)
        new.ab = {k: (nn.Parameter(a.detach().clone()), nn.Parameter(b.detach().clone())) for k, (a, b) in self.ab.items()}
        return new

    def merged(self, model):
        out = {}
        for i, (att, ff) in enumerate(zip(model.attention_layers, model.forward_layers)):
            delta = {p: self.scale * self.ab[(i, p)][1] @ self.ab[(i, p)][0] for p in PARTS}
            out[f'attention_layers.{i}.in_proj_weight'] = att.in_proj_weight + torch.cat([delta['q'], delta['k'], delta['v']])
            out[f'attention_layers.{i}.out_proj.weight'] = att.out_proj.weight + delta['out']
            for c in ('conv1', 'conv2'):
                out[f'forward_layers.{i}.{c}.weight'] = getattr(ff, c).weight + delta[c].unsqueeze(-1)
        return out


class _Feats(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, seqs):
        return self.m.log2feats(seqs)


def lora_feats(model, lora, seqs):
    """States of all positions [B, L, d] of the backbone with the adapter added."""
    params = {'m.' + k: v for k, v in lora.merged(model).items()}
    return torch.func.functional_call(_Feats(model), params, (seqs,))


@torch.no_grad()
def encode_positions(model, lora, seqs):
    """Region representation of every position [B, L, d]: the adapter's states averaged over the item positions up
    to i, then normalized (official encode_prompts_to_vecs_sasrec: mean pooling in eval mode, applied to every prefix).
    A position with no item before it gives a zero vector."""
    was = model.training
    model.eval()
    h = lora_feats(model, lora, seqs)
    model.train(was)
    m = (seqs != 0).unsqueeze(-1).float()
    s = torch.cumsum(h * m, dim=1) / torch.cumsum(m, dim=1).clamp_min(1.0)
    return s / (s.norm(dim=-1, keepdim=True) + 1e-12)


# official SASRec_RAIE.py L667-669
def l2_normalize(X: np.ndarray, eps: float = 1e-12):
    n = np.linalg.norm(X, axis=1, keepdims=True) + eps
    return (X / n).astype(np.float32)

# official SASRec_RAIE.py L671-687
def spherical_kmeans(X: np.ndarray, K: int, niter=30, seed=42):
    # the official code uses faiss when it is installed; the paper's runs used scikit-learn
    from sklearn.cluster import KMeans
    skm = KMeans(n_clusters=K, n_init=10, max_iter=300, random_state=seed)
    lab = skm.fit_predict(X)
    C = l2_normalize(skm.cluster_centers_)
    return C.astype(np.float32), lab.astype(np.int32)

# official SASRec_RAIE.py L689-698
def per_cluster_radius(X, C, labels, q=0.9):
    K = C.shape[0]
    R = np.zeros(K, np.float32)
    for k in range(K):
        idx = np.where(labels == k)[0]
        if len(idx) == 0: continue
        dots = X[idx] @ C[k]
        ang = np.arccos(np.clip(dots, -1, 1))
        R[k] = np.quantile(ang, q).astype(np.float32)
    return R

# official SASRec_RAIE.py L700-709
def per_cluster_ang_std(X, C, labels):
    K = C.shape[0]
    sig = np.zeros(K, np.float32)
    for k in range(K):
        idx = np.where(labels == k)[0]
        if len(idx) == 0: continue
        dots = X[idx] @ C[k]
        ang = np.arccos(np.clip(dots, -1, 1))
        sig[k] = ang.std().astype(np.float32)
    return sig


class RegionBank:
    """Region editing of the official RegionBankSASRec (numpy). The model and the adapters are handled by RAIE.
    Changes: it takes representation vectors, writes no files, and records the regions deleted by merging in self.deleted."""

    def __init__(self, K=3, q=0.9, beta_post=8.0, delta_min=0.05, n0=5.0, kappa_ema=0.2, lam_new=-1.0):
        self.K = K
        self.q = q
        self.beta_post = beta_post
        self.delta_min = delta_min
        self.n0 = n0
        self.kappa_ema = kappa_ema
        self.lam_new = lam_new
        self.C = None
        self.R = None
        self.sig = None
        self.S = None
        self.n = None
        self.kappa = None
        self.pi = None
        self.C0 = None
        self.orig_idx_by_k: Dict[int, List[int]] = {}
        self.deleted: List[int] = []

    # official fit_regions_on_original (L968-984): the part after encoding (no np.savez)
    def fit(self, X: np.ndarray, seed=42):
        C, labels = spherical_kmeans(X, self.K, niter=30, seed=seed)
        R = per_cluster_radius(X, C, labels, q=self.q)
        sig = per_cluster_ang_std(X, C, labels)
        self.C, self.R, self.sig = C, R, sig
        self.C0 = C.copy()
        self._init_vmf_from_labels(X, labels)
        self.orig_idx_by_k = {k: [] for k in range(self.K)}
        for i, k in enumerate(labels): self.orig_idx_by_k[int(k)].append(i)
        return labels

    # official refresh_original_assignments (L1104-1118): the part after encoding
    def assign(self, X: np.ndarray):
        if X.size == 0:
            self.orig_idx_by_k = {k: [] for k in range(self.C.shape[0])}
            return
        sims = X @ self.C.T
        scores = np.log(np.clip(self.pi, 1e-8, None))[None, :] + sims * self.kappa[None, :]
        route_k = np.argmax(scores, axis=1)
        self.orig_idx_by_k = {k: [] for k in range(self.C.shape[0])}
        for i, k in enumerate(route_k):
            self.orig_idx_by_k[int(k)].append(i)

    # official RegionBankSASRec.map_finetune (L986-1082): the part after encoding; it takes the vectors Xn, no np.savez
    def map_finetune(self, Xn: np.ndarray, pool_min=200, bic_gain=1e4):
        buckets: Dict[int, List[int]] = {k: [] for k in range(self.C.shape[0])}
        add_pool, add_fallback, soft_pairs = [], [], []
        for i in range(Xn.shape[0]):
            x = Xn[i]
            act, k1, k2, p1, p2 = self._decide_action(x)
            if act == "update":
                buckets[k1].append(i)
                self.S[k1] += x
                self.n[k1] += 1.0
            elif act == "expand":
                buckets[k1].append(i)
                s = p1 + p2 + 1e-8
                w1, w2 = p1 / s, p2 / s
                soft_pairs.append((i, k1, k2, float(w1), float(w2)))
                self.S[k1] += 0.25 * x
                self.n[k1] += 0.25
            else:
                add_pool.append(i)
                add_fallback.append((i, k1))
                soft_pairs.append((i, k1, k2, 0.3, 0.0))
        self._recompute_mu_kappa_pi()

        if len(add_pool) >= pool_min:
            Xp = Xn[add_pool]
            centers = self._propose_new_centers(Xp, max_new=2)

            # BIC acceptance check (same logic as original)
            if len(centers)>0:
                # Approximate BIC: compare max-likelihood gain with complexity penalty.
                sims_old = Xp @ self.C.T
                scores_old = np.log(np.clip(self.pi, 1e-8, None))[None, :] + sims_old * self.kappa[None, :]
                ll_old = float(np.max(scores_old, axis=1).sum())

                def _est_kappa(mu):
                    dots = Xp @ mu
                    rbar = float(np.mean(np.clip(dots, -1, 1)))
                    d = Xp.shape[1]
                    return max(1.0, min(1e6, (rbar * (d - rbar**2)) / max(1e-6, (1 - rbar**2))))

                addC = np.stack(centers, 0).astype(np.float32)
                kappa_new = np.array([_est_kappa(mu) for mu in addC], np.float32)
                sims_new = Xp @ addC.T
                score_new = sims_new * kappa_new[None, :]
                w = np.maximum(score_new.mean(0), 1e-6)
                w = w / (w.sum() + 1e-8)
                eps = 0.10
                all_mu = np.vstack([self.C, addC])
                all_kappa = np.concatenate([self.kappa, kappa_new])
                all_pi = np.concatenate([self.pi * (1 - eps), w * eps])
                all_pi = all_pi / (all_pi.sum() + 1e-8)
                sims_all = Xp @ all_mu.T
                scores_all = np.log(np.clip(all_pi, 1e-8, None))[None, :] + sims_all * all_kappa[None, :]
                ll_new = float(np.max(scores_all, axis=1).sum())
                d = Xp.shape[1]
                K0 = self.C.shape[0]
                K1 = K0 + len(centers)
                bic_old = ll_old - 0.5 * (K0 * d) * np.log(Xp.shape[0] + 1e-8)
                bic_new = ll_new - 0.5 * (K1 * d) * np.log(Xp.shape[0] + 1e-8)
                accept = (bic_new - bic_old) > bic_gain
            else:
                accept = False

            if accept:
                K_old = self.C.shape[0]
                for mu_new in centers:
                    self.S = np.vstack([self.S, mu_new[None, :]])
                    self.n = np.append(self.n, 1.0)
                if self.C0 is None: self.C0 = self.C.copy()
                self.C0 = np.vstack([self.C0, np.stack(centers, 0)])
                self._recompute_mu_kappa_pi()
                for k in range(K_old, self.C.shape[0]):
                    if k not in buckets: buckets[k] = []
                sims = Xp @ np.stack(centers, 0).T
                assign = np.argmax(sims, axis=1)
                self._sync_R_sig(new_centers=centers, Xp=Xp, assign=assign)
                for j, i in enumerate(add_pool):
                    buckets[K_old + int(assign[j])].append(i)
            else:
                for i, k1 in add_fallback:
                    buckets[k1].append(i)
        else:
            for i, k1 in add_fallback:
                buckets[k1].append(i)

        self._maybe_merge_by_angle(angle_thr=np.deg2rad(12), max_pairs=0)
        # After region edits (add/merge), re-assign finetune samples to final regions.
        buckets, soft_pairs = self._reroute_from_vecs(Xn)
        return buckets, soft_pairs

    # official RegionBankSASRec._init_vmf_from_labels (L824-831)
    def _init_vmf_from_labels(self, X: np.ndarray, labels: np.ndarray):
        K, H = self.C.shape[0], X.shape[1]
        self.S = np.zeros((K, H), np.float32)
        self.n = np.zeros((K,), np.float32)
        for i, k in enumerate(labels.astype(int)):
            self.S[k] += X[i]
            self.n[k] += 1.0
        self._recompute_mu_kappa_pi()

    # official RegionBankSASRec._recompute_mu_kappa_pi (L833-860)
    def _recompute_mu_kappa_pi(self):
        eps = 1e-12
        if self.C0 is None: self.C0 = self.C.copy()
        S_hat = self.S + self.n0 * self.C0
        n_hat = self.n + self.n0
        normS = np.linalg.norm(S_hat, axis=1, keepdims=True) + eps
        C_new = S_hat / normS
        d = C_new.shape[1]
        r = (normS.squeeze(-1)) / np.maximum(n_hat, 1e-6)
        kappa_new = (r * (d - r ** 2)) / np.clip(1.0 - r ** 2, 1e-6, None)
        kappa_new = np.clip(kappa_new, 1.0, 1e6).astype(np.float32)
        if self.kappa is None:
            self.kappa = kappa_new
        else:
            K_old = int(self.kappa.shape[0])
            K_new = int(kappa_new.shape[0])
            if K_old == K_new:
                self.kappa = (1.0 - self.kappa_ema) * self.kappa + self.kappa_ema * kappa_new
            elif K_old < K_new:
                kappa = np.empty((K_new,), np.float32)
                kappa[:K_old] = (1.0 - self.kappa_ema) * self.kappa + self.kappa_ema * kappa_new[:K_old]
                kappa[K_old:] = kappa_new[K_old:]
                self.kappa = kappa
            else:
                self.kappa = (1.0 - self.kappa_ema) * self.kappa[:K_new] + self.kappa_ema * kappa_new
        nsum = float(np.maximum(n_hat.sum(), 1.0))
        self.pi = (n_hat / nsum).astype(np.float32)
        self.C = C_new.astype(np.float32)

    # official RegionBankSASRec._scores_post (L862-871)
    def _scores_post(self, x: np.ndarray):
        sims = self.C @ x
        scores = np.log(np.clip(self.pi, 1e-8, None)) + self.kappa * sims
        top2 = np.argsort(scores)[-2:]
        k2, k1 = int(top2[0]), int(top2[1])
        s1, s2 = float(scores[k1]), float(scores[k2])
        z = scores - scores.max()
        p = np.exp(self.beta_post * z)
        p = p / (p.sum() + 1e-8)
        return k1, k2, s1, s2, float(p[k1]), float(p[k2])

    # official RegionBankSASRec._assign_by_posterior (L873-876)
    def _assign_by_posterior(self, X: np.ndarray) -> np.ndarray:
        sims = X @ self.C.T
        scores = np.log(np.clip(self.pi, 1e-8, None))[None, :] + sims * self.kappa[None, :]
        return np.argmax(scores, axis=1).astype(np.int32)

    # official RegionBankSASRec._tau_assign (L878-879)
    def _tau_assign(self, k: int, a0: float = 0.5, a1: float = 0.1):
        return 1.0 / (1.0 + np.exp(-(a0 + a1 * np.log(self.kappa[k] + 1e-6))))

    # official RegionBankSASRec._decide_action (L881-887)
    def _decide_action(self, x: np.ndarray):
        k1, k2, s1, s2, p1, p2 = self._scores_post(x)
        tau1 = self._tau_assign(k1)
        if s1 < self.lam_new and p1 < tau1 * 0.7: return ("add", k1, k2, p1, p2)
        if p1 >= tau1 and (p1 - p2) >= self.delta_min: return ("update", k1, k2, p1, p2)
        if p1 >= tau1: return ("expand", k1, k2, p1, p2)
        return ("add", k1, k2, p1, p2)

    # official RegionBankSASRec._propose_new_centers (L889-898)
    def _propose_new_centers(self, Xp: np.ndarray, max_new=2):
        if Xp.shape[0] == 0: return []
        cand = []
        mu1 = Xp.mean(0)
        mu1 /= (np.linalg.norm(mu1) + 1e-12)
        cand.append(mu1.astype(np.float32))
        if Xp.shape[0] >= 50 and max_new >= 2:
            C2, _ = spherical_kmeans(Xp, 2, niter=20, seed=42)
            cand.extend([C2[0], C2[1]])
        return cand[:max_new]

    # official RegionBankSASRec._sync_R_sig (L900-923)
    def _sync_R_sig(self, new_centers=None, Xp=None, assign=None):
        K = self.C.shape[0]
        if self.R is None:  self.R = np.zeros((0,), np.float32)
        if self.sig is None: self.sig = np.zeros((0,), np.float32)
        if self.R.shape[0] < K:
            add_n = K - self.R.shape[0]
            mR = float(np.median(self.R)) if self.R.size else 0.30
            ms = float(np.median(self.sig)) if self.sig.size else 0.10
            addR = np.full((add_n,), mR, np.float32)
            addS = np.full((add_n,), ms, np.float32)
            if (new_centers is not None) and (Xp is not None) and (assign is not None):
                for t in range(min(add_n, len(new_centers))):
                    idx = np.where(assign == t)[0]
                    if idx.size:
                        mu = new_centers[t]
                        dots = Xp[idx] @ mu
                        ang = np.arccos(np.clip(dots, -1, 1))
                        addR[t] = np.quantile(ang, self.q).astype(np.float32)
                        addS[t] = ang.std().astype(np.float32)
            self.R = np.concatenate([self.R, addR])
            self.sig = np.concatenate([self.sig, addS])
        elif self.R.shape[0] > K:
            self.R = self.R[:K]
            self.sig = self.sig[:K]

    # official RegionBankSASRec._maybe_merge_by_angle (L925-955), plus one line that records the deleted regions
    def _maybe_merge_by_angle(self, angle_thr=np.deg2rad(12), max_pairs=1):
        K = self.C.shape[0]
        if K <= 1: return
        pairs = []
        for i in range(K):
            for j in range(i+1, K):
                ang = np.arccos(np.clip(self.C[i] @ self.C[j], -1, 1))
                if ang < angle_thr: pairs.append((ang, i, j))
        pairs.sort()
        merged = 0
        for _, i, j in pairs:
            if i >= self.C.shape[0] or j >= self.C.shape[0]: continue
            self.S[i] = self.S[i] + self.S[j]
            self.n[i] = self.n[i] + self.n[j]
            self.S = np.delete(self.S, j, axis=0)
            self.n = np.delete(self.n, j, axis=0)
            self.C = np.delete(self.C, j, axis=0)
            if self.C0 is not None:
                self.C0 = np.delete(self.C0, j, axis=0)
            if self.R is not None:
                self.R = np.delete(self.R, j, axis=0)
            if self.sig is not None:
                self.sig = np.delete(self.sig, j, axis=0)
            if self.kappa is not None:
                self.kappa = np.delete(self.kappa, j, axis=0)
            if self.pi is not None:
                self.pi = np.delete(self.pi, j, axis=0)
            self.deleted.append(j)   # added: index of the deleted region (its adapter is deleted too)
            merged += 1
            if merged >= max_pairs: break
        self._recompute_mu_kappa_pi()
        self._sync_R_sig()

    # official RegionBankSASRec._reroute_from_vecs (L1084-1102)
    def _reroute_from_vecs(self, Xn: np.ndarray):
        if Xn.size == 0:
            return {k: [] for k in range(self.C.shape[0])}, []
        sims = Xn @ self.C.T
        scores = np.log(np.clip(self.pi, 1e-8, None))[None, :] + sims * self.kappa[None, :]
        soft_pairs = []
        buckets: Dict[int, List[int]] = {k: [] for k in range(self.C.shape[0])}
        final_assign = self._assign_by_posterior(Xn)
        for i in range(Xn.shape[0]):
            z = scores[i]
            top2 = np.argsort(z)[-2:]
            k2, k1 = int(top2[0]), int(top2[1])
            z = z - z.max()
            p = np.exp(self.beta_post * z)
            p = p / (p.sum() + 1e-8)
            p1, p2 = float(p[k1]), float(p[k2])
            buckets[int(final_assign[i])].append(i)
            soft_pairs.append((i, k1, k2, p1, p2))
        return buckets, soft_pairs


class ResItemEmb(nn.Module):
    """Item vector e_j = block-0 vector + r_j. r starts at 0, is shared by all adapters and is used on the input and
    the output side. The official code edits the rows of target items; here the block-0 vectors stay fixed."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        n, d = base.weight.shape
        self.res = nn.Embedding(n, d).to(base.weight.device)
        nn.init.zeros_(self.res.weight)

    def forward(self, ids):
        return self.base(ids) + self.res(ids)

    @property
    def weight(self):
        return self.base.weight + self.res.weight


def region_weights(k, bucket, soft_pairs, idx_c, idx_o, orig_idx_by_k, n_rows, L, seed, orig_mix_ratio=0.7):
    """Loss weight of every training position [n_rows, L] for region k, the training set of the official train_regions:
    the region's samples, min(n_orig, number of past samples of the region) past samples, and int(round(2w)) copies of
    each soft pair. Copies are counted as weights."""
    w = np.zeros((n_rows, L), dtype=np.float32)
    for i in bucket:
        w[idx_c[i]] += 1
    orig = orig_idx_by_k.get(k, [])
    if orig and orig_mix_ratio > 0:
        n_orig = int(round(len(bucket) * orig_mix_ratio / max(1e-8, 1.0 - orig_mix_ratio)))
        for i in np.random.RandomState(seed).choice(orig, size=min(n_orig, len(orig)), replace=False):
            w[idx_o[i]] += 1
    for (i, k1, k2, w1, w2) in soft_pairs:
        if k1 == k and w1 > 0:
            w[idx_c[i]] += max(0, int(round(w1 * 2)))
        if k2 == k and w2 > 0:
            w[idx_c[i]] += max(0, int(round(w2 * 2)))
    return w


class _Rows(Dataset):
    def __init__(self, ds, rows):
        self.ds, self.rows = ds, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        d = dict(self.ds[self.rows[j]])
        d['idx'] = self.rows[j]
        return d


def _len_group(n):
    return '1-2' if n <= 2 else '3-5' if n <= 5 else '6-10'


class RAIE:
    """After each block: train the default adapter, rebuild and edit the regions, train the region adapters
    (train_block). At test time a region is selected from the input and its adapter scores the items (predict)."""
    LR, ROW_LR, ANCHOR, ORIG_MIX, BATCH, OFFICIAL_EPOCHS = 5e-4, 0.4, 1e-4, 0.7, 256, 3

    def __init__(self, model, args):
        self.model, self.args = model, args
        self.r = args.lora_r
        self.seed = args.random_seed
        model.item_emb = ResItemEmb(model.item_emb)
        for p in model.parameters():
            p.requires_grad_(False)
        self.default = LoRA(model, r=self.r, alpha=2 * self.r)
        self.last_steps = 0
        self.block_id = None
        self.adapters = []
        self.bank = RegionBank()
        model.raie = self

    def _dev(self):
        return self.model.positional_emb.weight.device

    def _samples(self, instances, offset=0):
        """One sample per target position of a window: (representation, (window index, position), target item, prefix length)."""
        X, idx, tgt, plen = [], [], [], []
        for s in range(0, len(instances), 512):
            chunk = instances[s:s + 512]
            seqs = torch.tensor([c[1] for c in chunk], device=self._dev())
            pos = torch.tensor([c[2] for c in chunk])
            v = encode_positions(self.model, self.default, seqs).cpu()
            cnt = torch.cumsum((seqs != 0).long().cpu(), dim=1)
            r, p = torch.nonzero((pos != 0) & (cnt > 0), as_tuple=True)
            X.append(v[r, p].numpy())
            idx += [(offset + s + int(a), int(b)) for a, b in zip(r, p)]
            tgt += pos[r, p].tolist()
            plen += cnt[r, p].tolist()
        X = np.concatenate(X).astype(np.float32) if X else np.zeros((0, self.model.hidden_dims), np.float32)
        return X, idx, tgt, plen

    def route(self, seqs):
        """Region index of each sequence (official route_and_eval: argmax of log(pi) + kappa * sim); -1 for an empty
        input or when there is no region (the default adapter scores it)."""
        empty = ((seqs != 0).sum(1) == 0).cpu().numpy()
        if self.bank.C is None:
            return np.full(len(seqs), -1)
        x = encode_positions(self.model, self.default, seqs)[:, -1].cpu().numpy()
        k = np.argmax(np.log(np.clip(self.bank.pi, 1e-8, None))[None, :] + (x @ self.bank.C.T) * self.bank.kappa[None, :], axis=1)
        k[empty] = -1
        return k

    @torch.no_grad()
    def predict(self, model, **batch):
        seqs = batch['seq']
        final = lora_feats(model, self.default, seqs)[:, -1]
        route = self.route(seqs)
        for k in sorted(set(route.tolist()) - {-1}):
            if self.adapters[k] is not None:
                sel = torch.as_tensor(route == k, device=seqs.device)
                final[sel] = lora_feats(model, self.adapters[k], seqs[sel])[:, -1]
        return torch.sigmoid(final @ model.out_matrix().T)

    def _new_regions(self, Xo):
        """Official fit_regions_on_original, once per block: a new region bank fitted on all past samples; all region
        adapters are dropped (a region adapter starts as a copy of the default adapter). Returns the k-means labels."""
        self.bank = RegionBank()
        labels = self.bank.fit(Xo)
        K = self.bank.C.shape[0]
        self.adapters = [None] * K
        print(f'\t[RAIE] block {self.block_id} regions: fit on {len(Xo)} past positions -> {K} regions, '
              f'sizes {np.bincount(labels, minlength=K).tolist()}')
        return labels

    def _drop_merged(self, block_id=None):
        for j in self.bank.deleted:
            print(f'\t[RAIE] block {block_id} merge: region {j} merged into a neighbour, its adapter dropped')
            del self.adapters[j]
        self.bank.deleted = []

    def _edit_regions(self, Xc, block_id=None, pool_min=200):
        """Official map_finetune, then the adapter list is aligned with the regions: slots for new regions are added
        first, then the adapters of merged regions are removed."""
        acts = [self.bank._decide_action(x)[0] for x in Xc]
        buckets, soft = self.bank.map_finetune(Xc, pool_min=pool_min)
        # The official code renumbers regions on a merge without updating orig_idx_by_k. That is only correct when the
        # merged region was created by the edit (index >= number of k-means regions), so stop otherwise.
        if any(j < len(self.bank.orig_idx_by_k) for j in self.bank.deleted):
            raise RuntimeError('[RAIE] a k-means region was merged: the official code leaves orig_idx_by_k out of date')
        self.adapters += [None] * (self.bank.C.shape[0] + len(self.bank.deleted) - len(self.adapters))
        self._drop_merged(block_id)
        assert len(self.adapters) == self.bank.C.shape[0]
        return acts, buckets, soft

    def _log_len(self, tag, route, lens):
        route, groups = np.asarray(route), np.array([_len_group(n) for n in lens])
        rows = {k: {g: int(((route == k) & (groups == g)).sum()) for g in ('1-2', '3-5', '6-10')} for k in sorted(set(route.tolist()))}
        print(f'\t[RAIE] {tag}: region x prefix length {rows}')

    @torch.no_grad()
    def _val_hit(self, lora, seqs, tgt, keep):
        """Validation Hit@20 with the same candidates as eval_utils.evaluate."""
        self.model.eval()
        E = self.model.out_matrix()
        hits = []
        for s in range(0, len(seqs), 512):
            sc = lora_feats(self.model, lora, seqs[s:s + 512])[:, -1] @ E.T
            sc[:, ~keep] = -float('inf')
            t = tgt[s:s + 512].view(-1, 1)
            hits.append(((sc > sc.gather(1, t)).sum(1) + 1 <= 20).float())
        return torch.cat(hits).mean().item()

    def _loss(self, lora, b, w):
        dev = w.device
        seqs, pos, neg = b['train_seq'].to(dev), b['pos_seq'].to(dev), b['neg_seq'].to(dev)
        h = lora_feats(self.model, lora, seqs)
        E = self.model.item_emb
        pl = (h * E(pos)).sum(-1)
        nl = (h.unsqueeze(1) * E(neg)).sum(-1)
        wp = w * (pos != 0)
        wn = wp.unsqueeze(1) * (neg != 0)
        lp = (F.binary_cross_entropy_with_logits(pl, torch.ones_like(pl), reduction='none') * wp).sum() / wp.sum().clamp_min(1e-8)
        ln = (F.binary_cross_entropy_with_logits(nl, torch.zeros_like(nl), reduction='none') * wn).sum() / wn.sum().clamp_min(1e-8)
        return lp + ln

    def _fit(self, lora, ds, w, rows, row_lr, wd, clip, val):
        """Train the adapter and the residual rows of the target items (the other rows get zero gradient). With val:
        early stopping as in train_utils.train; without: the official 3 epochs."""
        model, dev, args = self.model, self._dev(), self.args
        res = model.item_emb.res.weight
        params = lora.parameters()
        for p in params:
            p.requires_grad_(True)
        ids = torch.tensor(sorted(rows), dtype=torch.long, device=dev)
        keep = torch.zeros(res.shape[0], 1, device=dev)
        keep[ids] = 1.0
        res.requires_grad_(True)
        hook = res.register_hook(lambda g: g * keep)
        res0 = res.detach().clone()
        opt = torch.optim.AdamW([{'params': params, 'lr': self.LR, 'weight_decay': wd},
                                 {'params': [res], 'lr': self.LR * row_lr, 'weight_decay': 0.0}])
        Wt = torch.as_tensor(w)
        loader = DataLoader(_Rows(ds, np.nonzero(w.sum(1) > 0)[0].tolist()), batch_size=self.BATCH, shuffle=True)
        ds.mode = 'Train'
        best, best_ep, patience, snap, ep = -1.0, 0, 0, None, 0
        self.last_steps = 0
        for ep in range(1, (args.max_epoch if val is not None else self.OFFICIAL_EPOCHS) + 1):
            ds.neg_sampling_train()
            model.train()
            for b in loader:
                loss = self._loss(lora, b, Wt[b['idx']].to(dev))
                if ids.numel():
                    loss = loss + self.ANCHOR * (res[ids] - res0[ids]).pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_(params + [res], clip)
                opt.step()
                self.last_steps += 1
            if val is None or not (ep == 1 or ep % args.val_cycle == 0):
                continue
            h = self._val_hit(lora, *val)
            if h > best:
                best, best_ep, patience = h, ep, 0
                snap = ([p.detach().clone() for p in params], res.detach().clone())
            elif ep > args.warm_epoch:
                patience += args.val_cycle
                if patience >= args.early_stop:
                    break
        if snap is not None:
            for p, s in zip(params, snap[0]):
                p.data.copy_(s)
            res.data.copy_(snap[1])
        hook.remove()
        res.requires_grad_(False)
        for p in params:
            p.requires_grad_(False)
        model.eval()
        return best_ep, ep, best

    def train_block(self, ds, n_cur, valid, seen_items, block_id, test=None):
        """The first n_cur instances of ds are this block's training windows, the rest are past windows.
        valid: this block's validation instances (user, seq, target)."""
        dev = self._dev()
        self.block_id = block_id
        L = len(ds.data_instances[0][1])
        keep = torch.zeros(self.model.out_matrix().shape[0], dtype=torch.bool, device=dev)
        keep[torch.tensor(sorted(seen_items), device=dev)] = True
        keep[0] = False
        vs = torch.tensor([v[1] for v in valid], device=dev)
        vt = torch.tensor([v[2] for v in valid], device=dev)
        _, idx_c, tgt_c, len_c = self._samples(ds.data_instances[:n_cur])
        _, idx_o, _, _ = self._samples(ds.data_instances[n_cur:], offset=n_cur)
        w = region_weights(0, list(range(len(idx_c))), [], idx_c, idx_o, {}, len(ds), L, self.seed)
        r = self._fit(self.default, ds, w, set(tgt_c), row_lr=self.ROW_LR, wd=0.0, clip=1.0, val=(vs, vt, keep))
        print(f'\t[RAIE] block {block_id} default adapter: {len(idx_c)} positions + {int(w[n_cur:].sum())} buffer '
              f'(buffer share of the loss weight {w[n_cur:].sum() / max(1, w.sum()):.3f}), '
              f'best epoch {r[0]} / last {r[1]}, valid H@20 {r[2]:.4f}')
        Xc = self._samples(ds.data_instances[:n_cur])[0]
        Xo = self._samples(ds.data_instances[n_cur:], offset=n_cur)[0]
        print(f'\t[RAIE] block {block_id} past windows {len(ds.data_instances) - n_cur}')
        self._new_regions(Xo)
        acts, buckets, soft = self._edit_regions(Xc, block_id)
        print(f'\t[RAIE] block {block_id}: actions {{update: {acts.count("update")}, expand: {acts.count("expand")}, add: {acts.count("add")}}} '
              f'-> {self.bank.C.shape[0]} regions, buckets {[len(buckets[k]) for k in sorted(buckets)]}')
        route_c = np.full(len(idx_c), -1)
        for k, b in buckets.items():
            route_c[b] = k
        self._log_len(f'block {block_id} train positions', route_c, len_c)
        vr = self.route(vs)
        for k, bucket in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
            if not bucket:
                continue
            if self.adapters[k] is None:
                self.adapters[k] = self.default.clone()
            w = region_weights(k, bucket, soft, idx_c, idx_o, self.bank.orig_idx_by_k, len(ds), L, self.seed)
            sel = torch.as_tensor(vr == k, device=dev)
            r = self._fit(self.adapters[k], ds, w, {tgt_c[i] for i in bucket}, row_lr=1.0, wd=0.01, clip=None,
                          val=None)
            n_old = int(w[n_cur:].sum())
            print(f'\t[RAIE] block {block_id} region {k}: {len(bucket)} positions, {n_old} buffer '
                  f'(buffer share of the loss weight {n_old / max(1, w.sum()):.3f}), soft {int(w[:n_cur].sum()) - len(bucket)}, '
                  f'valid {int(sel.sum())}, best epoch {r[0]} / last {r[1]}, valid H@20 {r[2]:.4f}')
            print(f'\t[RAIE] block {block_id} region {k} official: new {len(bucket)} past {n_old} '
                  f'soft {int(w[:n_cur].sum()) - len(bucket)} steps {self.last_steps} epochs {r[1]}')
        if test:
            ts = torch.tensor([t[1] for t in test], device=dev)
            self._log_len(f'block {block_id} test windows', self.route(ts), (ts != 0).sum(1).tolist())
