from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class THNTConfig:
    max_iter: int = 300
    tolerance: float = 1e-8
    patience: int = 3
    min_iter: int = 100
    lambda_a: float = 0.9
    lambda_r: float = 0.9
    lambda_q: float = 60.0
    alignment: float = 2.5
    orthogonality: float = 2.0
    contrastive: float = 0.01
    mask_direct_edges: bool = True
    jaccard_gamma: float = 0.25
    top_p: int = 20
    window_m: int = 4
    restart_weight: float = 0.85
    decay_rate: float = 0.8
    power_steps: int = 15
    edge_ppr_rank: int = 32
    epsilon: float = 1e-9
    dtype: torch.dtype = torch.float32
    device: str = "cpu"
    num_threads: int | None = None


@dataclass(frozen=True)
class CommunityMLPConfig:
    hidden_dims: tuple[int, int] = (128, 64)
    epochs: int = 600
    learning_rate: float = 0.002
    weight_decay: float = 0.0
    dropout: float = 0.05
    temporal_weight: float = 4.0
    resolution: float = 1.0
    cross_entropy_weight: float = 1.0
    reconstruction_weight: float = 0.1
    modularity_weight: float = 1.0
    kmeans_n_init: int = 20
    grad_clip: float = 5.0
    device: str = "cpu"
    num_threads: int = 1


@dataclass(frozen=True)
class THNTResult:
    a: np.ndarray
    r: np.ndarray
    h: np.ndarray
    objective_history: tuple[float, ...]
    iterations: int


class _SharedCommunityMLP(nn.Module):
    def __init__(self, input_dim: int, recon_dim: int, num_communities: int, cfg: CommunityMLPConfig) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, cfg.hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dims[0], cfg.hidden_dims[1]),
            nn.GELU(),
        )
        self.community_head = nn.Linear(cfg.hidden_dims[1], num_communities)
        self.decoder = nn.Sequential(
            nn.Linear(cfg.hidden_dims[1], 64),
            nn.GELU(),
            nn.Linear(64, recon_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(x)
        return self.community_head(hidden), self.decoder(hidden)


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _build_contextual_features(h: np.ndarray, active: np.ndarray, temporal_weight: float) -> tuple[np.ndarray, np.ndarray]:
    local = np.asarray(h, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(local, axis=2, keepdims=True), 1e-12)
    local = np.where(active[:, :, None], local / norms, 0.0)
    time_count = local.shape[0]
    context = local.transpose(1, 0, 2).reshape(local.shape[1], -1) / math.sqrt(time_count)
    if temporal_weight == 0.0:
        full = local
    else:
        broadcast_ctx = np.broadcast_to(temporal_weight * context, (time_count, *context.shape))
        full = np.concatenate([local, broadcast_ctx], axis=2)
    return local, np.asarray(full, dtype=np.float32)


def load_sparse_snapshots(edge_file, node_count: int, time_count: int) -> list[sp.csr_matrix]:
    rows: list[list[int]] = [[] for _ in range(time_count)]
    cols: list[list[int]] = [[] for _ in range(time_count)]
    with open(edge_file, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) != 3:
                continue
            t, u, v = int(parts[0]) - 1, int(parts[1]) - 1, int(parts[2]) - 1
            if 0 <= t < time_count and 0 <= u < node_count and 0 <= v < node_count and u != v:
                rows[t].append(u)
                cols[t].append(v)
                rows[t].append(v)
                cols[t].append(u)
    mats: list[sp.csr_matrix] = []
    for t in range(time_count):
        data = np.ones(len(rows[t]), dtype=np.float32)
        m = sp.csr_matrix((data, (rows[t], cols[t])), shape=(node_count, node_count), dtype=np.float32)
        m.sum_duplicates()
        m.data[:] = 1.0
        mats.append(m)
    return mats


def build_sparse_augmented_slices(
    snapshots_csr: Sequence[sp.csr_matrix],
    *,
    gamma: float = 0.25,
    top_p: int = 20,
) -> tuple[list[sp.csr_matrix], np.ndarray]:
    w_list: list[sp.csr_matrix] = []
    for k, x_k in enumerate(snapshots_csr):
        n = x_k.shape[0]
        if top_p > 0 and x_k.nnz > 0:
            deg = np.asarray(x_k.sum(axis=1)).ravel().astype(np.float64)
            inter = (x_k @ x_k.T).tocsr()
            inter.setdiag(0.0)
            inter.eliminate_zeros()

            indptr = inter.indptr
            indices = inter.indices
            data = inter.data.astype(np.float64)

            new_rows: list[int] = []
            new_cols: list[int] = []
            new_vals: list[float] = []
            for i in range(n):
                start, end = indptr[i], indptr[i + 1]
                if start == end:
                    continue
                cols_i = indices[start:end]
                inter_i = data[start:end]
                union_i = deg[i] + deg[cols_i] - inter_i
                jacc_i = np.divide(inter_i, union_i, out=np.zeros_like(inter_i), where=union_i > 0)
                if len(jacc_i) > top_p:
                    top_idx = np.argpartition(jacc_i, -top_p)[-top_p:]
                    cols_i = cols_i[top_idx]
                    jacc_i = jacc_i[top_idx]
                nz = jacc_i > 0
                if np.any(nz):
                    c_keep = cols_i[nz]
                    v_keep = jacc_i[nz]
                    new_rows.extend([i] * len(c_keep))
                    new_cols.extend(c_keep.tolist())
                    new_vals.extend(v_keep.tolist())

            j_sp = sp.csr_matrix((new_vals, (new_rows, new_cols)), shape=(n, n), dtype=np.float32)
            j_sp = 0.5 * (j_sp + j_sp.T)
            weight_j = 1.0 if k == 0 else (1.0 - gamma)
            w_k = (weight_j * j_sp + x_k).tocsr()
        else:
            w_k = x_k.copy().tocsr()
        w_k.eliminate_zeros()
        w_list.append(w_k)

    s_norm2 = np.array([float(w_k.data.dot(w_k.data)) for w_k in w_list], dtype=np.float64)
    return w_list, s_norm2


def build_diffusion_operators(
    snapshots_csr: Sequence[sp.csr_matrix],
    *,
    restart_weight: float = 0.85,
    decay_rate: float = 0.8,
    edge_ppr_rank: int = 32,
    epsilon: float = 1e-12,
) -> tuple[sp.csr_matrix, list[sp.csr_matrix], np.ndarray]:
    t_count = len(snapshots_csr)
    n = snapshots_csr[0].shape[0]
    agg = sp.csr_matrix((n, n), dtype=np.float64)
    for k, x_k in enumerate(snapshots_csr):
        agg = agg + (decay_rate ** (t_count - k - 1)) * x_k.astype(np.float64)
    agg = 0.5 * (agg + agg.T)

    deg = np.asarray(agg.sum(axis=1)).ravel()
    inv_sqrt = np.zeros_like(deg)
    nz = deg > epsilon
    inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
    d_inv = sp.diags(inv_sqrt)
    m_tilde = (d_inv @ agg @ d_inv).tocsr()

    q = min(edge_ppr_rank, max(2, n - 2))
    try:
        eigvals, eigvecs = eigsh(m_tilde, k=q, which="LA")
        eigvals = np.clip(eigvals, -0.99, 0.9999)
        scales = (1.0 - restart_weight) * (restart_weight * eigvals) / np.maximum(1.0 - restart_weight * eigvals, 1e-6)
        u_scaled = eigvecs * np.sqrt(np.maximum(scales, 0.0))[None, :]
        p_norm2_base = float(np.sum(((1.0 - restart_weight) / np.maximum(1.0 - restart_weight * eigvals, 1e-6)) ** 2))
    except Exception:
        u_scaled = np.zeros((n, 1), dtype=np.float64)
        p_norm2_base = float(n * (1.0 - restart_weight) ** 2)

    p_on_edges: list[sp.csr_matrix] = []
    p_neg_norm2 = np.empty(t_count, dtype=np.float64)
    for k, x_k in enumerate(snapshots_csr):
        coo = x_k.tocoo()
        if coo.nnz > 0:
            vals = np.sum(u_scaled[coo.row] * u_scaled[coo.col], axis=1)
            vals = np.maximum(vals, 0.0).astype(np.float32)
            px_k = sp.csr_matrix((vals, (coo.row, coo.col)), shape=(n, n), dtype=np.float32)
            p_neg_norm2[k] = max(0.0, p_norm2_base - float(np.dot(vals, vals)))
        else:
            px_k = sp.csr_matrix((n, n), dtype=np.float32)
            p_neg_norm2[k] = p_norm2_base
        p_on_edges.append(px_k)

    return m_tilde.astype(np.float32), p_on_edges, p_neg_norm2


def _scipy_csr_to_torch(mat: sp.csr_matrix, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    csr = mat.tocsr()
    crow = torch.from_numpy(csr.indptr.astype(np.int64))
    col = torch.from_numpy(csr.indices.astype(np.int64))
    val = torch.from_numpy(csr.data).to(dtype=dtype)
    return torch.sparse_csr_tensor(crow, col, val, size=csr.shape, dtype=dtype, device=device)


def _scipy_coo_to_torch(mat: sp.csr_matrix, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    coo = mat.tocoo()
    indices = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    values = torch.from_numpy(coo.data).to(dtype=dtype)
    return torch.sparse_coo_tensor(indices, values, size=coo.shape, dtype=dtype, device=device).coalesce()


def fit_thnt(
    snapshots_csr: Sequence[sp.csr_matrix],
    rank: int,
    *,
    config: THNTConfig | None = None,
    seed: int = 0,
) -> THNTResult:
    cfg = config or THNTConfig()
    time_count = len(snapshots_csr)
    node_count = snapshots_csr[0].shape[0]
    if cfg.num_threads is not None:
        torch.set_num_threads(max(1, cfg.num_threads))

    device = _resolve_device(cfg.device)
    w_csr, s_norm2_np = build_sparse_augmented_slices(snapshots_csr, gamma=cfg.jaccard_gamma, top_p=cfg.top_p)
    w_torch = [_scipy_csr_to_torch(w_k, cfg.dtype, device) for w_k in w_csr]
    s_norm2 = torch.as_tensor(s_norm2_np, dtype=cfg.dtype, device=device)

    ones_col = torch.ones((node_count, 1), dtype=cfg.dtype, device=device)
    deg_list: list[torch.Tensor] = []
    for k in range(time_count):
        wk_1 = torch.sparse.mm(w_torch[k], ones_col).squeeze(1)
        d_k = wk_1 if k == 0 else (cfg.jaccard_gamma * deg_list[-1] + wk_1)
        deg_list.append(d_k)
    degree = torch.stack(deg_list, dim=0)
    edge_weight = torch.sum(degree, dim=1) / 2.0
    valid = edge_weight > cfg.epsilon
    mod_scale = torch.where(
        valid,
        cfg.lambda_q / (2.0 * edge_weight.clamp_min(cfg.epsilon)),
        torch.zeros_like(edge_weight),
    ).view(-1, 1, 1)
    inv_2m = (1.0 / (2.0 * edge_weight.clamp_min(cfg.epsilon))).view(-1, 1, 1)
    identity_r = torch.eye(rank, dtype=cfg.dtype, device=device)

    m_tilde_t: torch.Tensor | None = None
    px_torch: list[torch.Tensor] | None = None
    p_norm2: torch.Tensor | None = None
    if cfg.contrastive > 0.0:
        m_tilde_csr, px_csr, p_norm2_np = build_diffusion_operators(
            snapshots_csr,
            restart_weight=cfg.restart_weight,
            decay_rate=cfg.decay_rate,
            edge_ppr_rank=cfg.edge_ppr_rank,
        )
        m_tilde_t = _scipy_csr_to_torch(m_tilde_csr, cfg.dtype, device)
        px_torch = [_scipy_csr_to_torch(m, cfg.dtype, device) for m in px_csr]
        p_norm2 = torch.as_tensor(p_norm2_np, dtype=cfg.dtype, device=device)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    a = torch.rand((node_count, rank), dtype=cfg.dtype, generator=gen).to(device)
    r = torch.rand((time_count, rank, rank), dtype=cfg.dtype, generator=gen).to(device)
    h = torch.rand((time_count, node_count, rank), dtype=cfg.dtype, generator=gen).to(device)

    def compute_sa(a_mat: torch.Tensor) -> torch.Tensor:
        out: list[torch.Tensor] = []
        for k in range(time_count):
            wk_a = torch.sparse.mm(w_torch[k], a_mat)
            sk_a = wk_a if k == 0 else (cfg.jaccard_gamma * out[-1] + wk_a)
            out.append(sk_a)
        return torch.stack(out, dim=0)

    def compute_pa(a_mat: torch.Tensor) -> torch.Tensor:
        assert m_tilde_t is not None
        base = (1.0 - cfg.restart_weight) * a_mat
        y = base.clone()
        for _ in range(cfg.power_steps):
            y = base + cfg.restart_weight * torch.sparse.mm(m_tilde_t, y)
        return y.clamp_min(0.0)

    def compute_pneg_a(a_mat: torch.Tensor) -> torch.Tensor:
        pa = compute_pa(a_mat)
        if not cfg.mask_direct_edges or px_torch is None:
            return pa.unsqueeze(0).expand(time_count, -1, -1)
        out = [pa - torch.sparse.mm(px_torch[k], a_mat) for k in range(time_count)]
        return torch.stack(out, dim=0).clamp_min(0.0)

    def compute_sh(h_ten: torch.Tensor) -> torch.Tensor:
        out: list[torch.Tensor] = []
        for k in range(time_count):
            acc = torch.sparse.mm(w_torch[k], h_ten[k])
            coeff = cfg.jaccard_gamma
            for j in range(1, min(cfg.window_m, k + 1)):
                acc = acc + coeff * torch.sparse.mm(w_torch[k - j], h_ten[k])
                coeff *= cfg.jaccard_gamma
            out.append(acc)
        return torch.stack(out, dim=0)

    def contrastive_state(sa_ten: torch.Tensor, pneg_a_ten: torch.Tensor, a_mat: torch.Tensor, r_ten: torch.Tensor):
        assert p_norm2 is not None
        at_s_a = torch.matmul(a_mat.T, sa_ten)
        at_p_a = torch.matmul(a_mat.T, pneg_a_ten)
        cross_s = torch.sum(r_ten * at_s_a, dim=(1, 2))
        cross_p = torch.sum(r_ten * at_p_a, dim=(1, 2))
        margin = (s_norm2 - p_norm2) - 2.0 * (cross_s - cross_p)
        active = (margin > 0).to(dtype=cfg.dtype).view(-1, 1, 1)
        return margin, active

    objective_history: list[float] = []
    stable_steps = 0

    with torch.no_grad():
        for iteration in range(1, cfg.max_iter + 1):
            sa = compute_sa(a)
            pneg_a = compute_pneg_a(a) if cfg.contrastive > 0.0 else None
            active_a = None
            if cfg.contrastive > 0.0 and pneg_a is not None:
                _, active_a = contrastive_state(sa, pneg_a, a, r)

            ata = a.T @ a
            rt = r.transpose(1, 2)
            w_a = 1.0 if active_a is None else (1.0 + cfg.contrastive * active_a)
            num_a = torch.sum(w_a * (torch.bmm(sa, rt) + torch.bmm(sa, r)) + cfg.alignment * torch.bmm(h, rt), dim=0)

            r_ata_rt = torch.bmm(torch.matmul(r, ata), rt)
            rt_ata_r = torch.bmm(torch.matmul(rt, ata), r)
            r_rt = torch.bmm(r, rt)
            den_a = torch.sum(torch.matmul(a, r_ata_rt + rt_ata_r + cfg.alignment * r_rt), dim=0) + cfg.lambda_a * a
            if active_a is not None and pneg_a is not None:
                den_a = den_a + cfg.contrastive * torch.sum(
                    active_a * (torch.bmm(pneg_a, rt) + torch.bmm(pneg_a, r)), dim=0
                )
            a = a * num_a / den_a.clamp_min(cfg.epsilon)

            sa = compute_sa(a)
            pneg_a = compute_pneg_a(a) if cfg.contrastive > 0.0 else None
            active_r = None
            if cfg.contrastive > 0.0 and pneg_a is not None:
                _, active_r = contrastive_state(sa, pneg_a, a, r)

            ata = a.T @ a
            at_s_a = torch.matmul(a.T, sa)
            at_h = torch.matmul(a.T, h)
            w_r = 1.0 if active_r is None else (1.0 + cfg.contrastive * active_r)
            num_r = w_r * at_s_a + cfg.alignment * at_h

            ata_r = torch.matmul(ata, r)
            den_r = torch.matmul(ata_r, ata) + cfg.alignment * ata_r + cfg.lambda_r * r
            if active_r is not None and pneg_a is not None:
                at_p_a = torch.matmul(a.T, pneg_a)
                den_r = den_r + cfg.contrastive * active_r * at_p_a
            r = r * num_r / den_r.clamp_min(cfg.epsilon)

            s_h = compute_sh(h)
            deg_h = torch.einsum("ti,tir->tr", degree, h)
            b_h = degree.unsqueeze(2) * deg_h.unsqueeze(1) * inv_2m
            b_h = torch.where(valid.view(-1, 1, 1), b_h, torch.zeros_like(b_h))

            a_r = torch.matmul(a, r)
            ht_h = torch.bmm(h.transpose(1, 2), h)
            h_ht_h = torch.bmm(h, ht_h)
            num_h = mod_scale * s_h + 2.0 * cfg.orthogonality * h + cfg.alignment * a_r
            den_h = mod_scale * b_h + 2.0 * cfg.orthogonality * h_ht_h + cfg.alignment * h
            h = h * num_h / den_h.clamp_min(cfg.epsilon)

            ata = a.T @ a
            cross_s = torch.sum(r * at_s_a, dim=(1, 2))
            ata_r = torch.matmul(ata, r)
            quad = torch.sum(ata_r * torch.matmul(r, ata), dim=(1, 2))
            val = 0.5 * torch.sum(s_norm2 - 2.0 * cross_s + quad)
            val = val + 0.5 * cfg.lambda_a * torch.sum(a * a) + 0.5 * cfg.lambda_r * torch.sum(r * r)
            val = val + 0.5 * cfg.alignment * torch.sum((h - a_r) ** 2)
            ht_h = torch.bmm(h.transpose(1, 2), h)
            val = val + 0.5 * cfg.orthogonality * torch.sum((ht_h - identity_r) ** 2)

            s_h = compute_sh(h)
            h_sh = torch.sum(h * s_h, dim=(1, 2))
            deg_h = torch.einsum("ti,tir->tr", degree, h)
            h_bh = torch.sum(deg_h * deg_h, dim=1) / (2.0 * edge_weight.clamp_min(cfg.epsilon))
            mod_term = torch.where(
                valid,
                cfg.lambda_q * (h_sh - h_bh) / (4.0 * edge_weight.clamp_min(cfg.epsilon)),
                torch.zeros_like(edge_weight),
            )
            val = val - torch.sum(mod_term)
            if cfg.contrastive > 0.0 and pneg_a is not None:
                margin, _ = contrastive_state(sa, pneg_a, a, r)
                val = val + 0.5 * cfg.contrastive * torch.clamp_min(margin, 0.0).sum()

            current = float(val.item())
            objective_history.append(current)
            if len(objective_history) > 1:
                prev = objective_history[-2]
                rel = abs(current - prev) / max(1.0, abs(prev))
                stable_steps = stable_steps + 1 if rel <= cfg.tolerance else 0
            if iteration >= cfg.min_iter and stable_steps >= cfg.patience:
                break

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    return THNTResult(
        a=a.cpu().numpy(),
        r=r.cpu().numpy(),
        h=h.cpu().numpy(),
        objective_history=tuple(objective_history),
        iterations=len(objective_history),
    )


def infer_communities(
    h: np.ndarray,
    snapshots_csr: Sequence[sp.csr_matrix],
    num_communities: int,
    *,
    config: CommunityMLPConfig | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, float | int]]:
    cfg = config or CommunityMLPConfig()
    time_count = len(snapshots_csr)
    h_np = np.asarray(h, dtype=np.float32)

    deg_np = np.stack([np.asarray(x_k.sum(axis=1)).ravel().astype(np.float32) for x_k in snapshots_csr], axis=0)
    active = deg_np > 0.0

    device = _resolve_device(cfg.device)
    prev_threads = torch.get_num_threads()
    try:
        if device.type == "cpu":
            torch.set_num_threads(cfg.num_threads)
        with threadpool_limits(limits=cfg.num_threads):
            local, features = _build_contextual_features(h_np, active, cfg.temporal_weight)
            km = KMeans(num_communities, n_init=cfg.kmeans_n_init, random_state=seed).fit(features[active])
            pseudo = km.predict(features.reshape(-1, features.shape[2])).reshape(active.shape)

            torch.manual_seed(seed)
            model = _SharedCommunityMLP(features.shape[2], h_np.shape[2], num_communities, cfg).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

            x_t = torch.from_numpy(features).to(device)
            target = torch.from_numpy(local).to(device)
            mask = torch.from_numpy(active).to(device)
            pseudo_labels = torch.from_numpy(pseudo).long().to(device)

            if device.type == "cuda":
                adj_sp = [_scipy_coo_to_torch(x_k, torch.float32, device) for x_k in snapshots_csr]
            else:
                adj_sp = [_scipy_csr_to_torch(x_k, torch.float32, device) for x_k in snapshots_csr]
            degree = torch.from_numpy(deg_np).to(device)
            volume = degree.sum(dim=1).clamp_min(1e-8)

            def joint_objective() -> torch.Tensor:
                logits, recon = model(x_t)
                probs = logits.softmax(dim=2) * mask[:, :, None]
                ce = F.cross_entropy(logits[mask], pseudo_labels[mask])
                rec = F.mse_loss(recon[mask], target[mask])
                q_vals = []
                for k in range(time_count):
                    zk = probs[k]
                    xzk = torch.sparse.mm(adj_sp[k], zk)
                    t1 = torch.sum(zk * xzk)
                    dz = degree[k] @ zk
                    t2 = cfg.resolution * torch.sum(dz * dz) / volume[k]
                    q_vals.append((t1 - t2) / volume[k])
                neg_mod = -torch.stack(q_vals).mean()
                return cfg.cross_entropy_weight * ce + cfg.reconstruction_weight * rec + cfg.modularity_weight * neg_mod

            model.eval()
            with torch.no_grad():
                best_loss = float(joint_objective().item())
            best_epoch = 0
            best_state = copy.deepcopy(model.state_dict())

            for epoch in range(1, cfg.epochs + 1):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = joint_objective()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val = float(joint_objective().item())
                if val < best_loss:
                    best_loss, best_epoch = val, epoch
                    best_state = copy.deepcopy(model.state_dict())

            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                probs = model(x_t)[0].softmax(dim=2).cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            preds = probs.argmax(axis=2).astype(np.int64)
            return preds, {"num_communities": int(num_communities), "best_epoch": best_epoch, "best_loss": best_loss}
    finally:
        torch.set_num_threads(prev_threads)
