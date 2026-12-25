from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import scipy.sparse as sp
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score

from model import (
    CommunityMLPConfig,
    THNTConfig,
    fit_thnt,
    infer_communities,
    load_sparse_snapshots,
)

BASE_DIR = Path(__file__).resolve().parent
METRIC_NAMES = ("NMI", "Purity", "F1", "Modularity")
DEFAULT_SEEDS = (2051, 2052, 2053, 2054, 2055)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    edge_file: Path
    label_file: Path
    nodes: int
    times: int
    communities: int
    rank: int
    lambda_a: float
    lambda_r: float
    lambda_q: float
    alignment: float
    orthogonality: float
    contrastive: float
    use_float32: bool = False
    max_iter: int = 300


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="D1",
        edge_file=BASE_DIR / "data/primary/output_file_regrouped1.csv",
        label_file=BASE_DIR / "data/primary/output_realcom",
        nodes=242,
        times=7,
        communities=11,
        rank=10,
        lambda_a=0.9,
        lambda_r=0.9,
        lambda_q=60.0,
        alignment=2.5,
        orthogonality=2.0,
        contrastive=0.01,
    ),
    DatasetSpec(
        name="D2",
        edge_file=BASE_DIR / "data/primary/output_file_regrouped2.csv",
        label_file=BASE_DIR / "data/primary/output_realcom",
        nodes=242,
        times=8,
        communities=11,
        rank=10,
        lambda_a=0.9,
        lambda_r=0.9,
        lambda_q=60.0,
        alignment=2.5,
        orthogonality=2.0,
        contrastive=0.01,
    ),
    DatasetSpec(
        name="D3",
        edge_file=BASE_DIR / "data/work/newworkplace.txt",
        label_file=BASE_DIR / "data/work/newcomm.txt",
        nodes=92,
        times=10,
        communities=5,
        rank=8,
        lambda_a=0.01,
        lambda_r=0.01,
        lambda_q=0.1,
        alignment=10.0,
        orthogonality=10.0,
        contrastive=0.01,
    ),
    DatasetSpec(
        name="D4",
        edge_file=BASE_DIR / "data/hs11/new2011.csv",
        label_file=BASE_DIR / "data/hs11/newcomm2011.txt",
        nodes=126,
        times=4,
        communities=4,
        rank=8,
        lambda_a=0.1,
        lambda_r=10.0,
        lambda_q=100.0,
        alignment=10.0,
        orthogonality=10.0,
        contrastive=0.01,
    ),
    DatasetSpec(
        name="D5",
        edge_file=BASE_DIR / "data/hs12/new2012.csv",
        label_file=BASE_DIR / "data/hs12/newcomm2012.txt",
        nodes=180,
        times=7,
        communities=5,
        rank=10,
        lambda_a=0.9,
        lambda_r=0.9,
        lambda_q=200.0,
        alignment=0.5,
        orthogonality=10.0,
        contrastive=0.05,
    ),
    DatasetSpec(
        name="D6",
        edge_file=BASE_DIR / "data/brain/processed_newBrain1.txt",
        label_file=BASE_DIR / "data/brain/Braincomm.txt",
        nodes=5000,
        times=12,
        communities=10,
        rank=15,
        lambda_a=0.01,
        lambda_r=0.01,
        lambda_q=100.0,
        alignment=2.5,
        orthogonality=0.1,
        contrastive=0.0,
        use_float32=True,
    ),
)


def load_ground_truth(label_file: Path, node_count: int) -> np.ndarray:
    labels = np.full(node_count, -1, dtype=np.int64)
    with label_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) != 2:
                continue
            idx = int(parts[0]) - 1
            if 0 <= idx < node_count:
                labels[idx] = int(parts[1])
    return labels


def _contingency(true_labels: np.ndarray, pred_labels: np.ndarray) -> np.ndarray:
    tv, ti = np.unique(true_labels, return_inverse=True)
    pv, pi = np.unique(pred_labels, return_inverse=True)
    mat = np.zeros((len(tv), len(pv)), dtype=np.int64)
    np.add.at(mat, (ti, pi), 1)
    return mat


def purity_score(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    cm = _contingency(true_labels, pred_labels)
    return 0.0 if cm.size == 0 else float(np.sum(np.max(cm, axis=0)) / np.sum(cm))


def matching_f1(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    cm = _contingency(true_labels, pred_labels)
    if cm.size == 0:
        return 0.0
    rows, cols = linear_sum_assignment(-cm)
    tp = float(cm[rows, cols].sum())
    total = float(cm.sum())
    return 0.0 if total == 0.0 else float(tp / total)


def sparse_modularity(adj: sp.csr_matrix, labels: np.ndarray) -> float:
    deg = np.asarray(adj.sum(axis=1)).ravel()
    vol = float(deg.sum())
    if vol <= 0.0:
        return 0.0
    q_val = 0.0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        e_in = float(adj[idx][:, idx].sum())
        d_c = float(deg[idx].sum())
        q_val += e_in / vol - (d_c / vol) ** 2
    return float(q_val)


def evaluate_predictions(snapshots_csr: Sequence[sp.csr_matrix], ground_truth: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    scores: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    for adj, pred in zip(snapshots_csr, predictions):
        deg = np.asarray(adj.sum(axis=1)).ravel()
        mask = (deg > 0) & (ground_truth >= 0)
        if not np.any(mask):
            continue
        yt = ground_truth[mask]
        yp = pred[mask]
        idx = np.where(mask)[0]
        sub_adj = adj[idx][:, idx]
        scores["NMI"].append(float(normalized_mutual_info_score(yt, yp)))
        scores["Purity"].append(purity_score(yt, yp))
        scores["F1"].append(matching_f1(yt, yp))
        scores["Modularity"].append(sparse_modularity(sub_adj, yp))
    return {k: float(np.mean(v)) for k, v in scores.items()}


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _summarize(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def evaluate_dataset(ds: DatasetSpec, args: argparse.Namespace) -> dict:
    t0 = time.perf_counter()
    snapshots_csr = load_sparse_snapshots(ds.edge_file, ds.nodes, ds.times)
    ground_truth = load_ground_truth(ds.label_file, ds.nodes)
    t_load = time.perf_counter() - t0

    if args.device == "auto":
        run_device = "cuda" if (ds.nodes >= 1000 and torch.cuda.is_available()) else "cpu"
    else:
        run_device = args.device

    cfg = THNTConfig(
        max_iter=args.max_iter if args.max_iter is not None else ds.max_iter,
        lambda_a=ds.lambda_a,
        lambda_r=ds.lambda_r,
        lambda_q=ds.lambda_q,
        alignment=ds.alignment,
        orthogonality=ds.orthogonality,
        contrastive=ds.contrastive,
        mask_direct_edges=args.mask_direct_edges,
        jaccard_gamma=args.jaccard_gamma,
        top_p=args.top_p,
        window_m=args.window_m,
        dtype=torch.float32 if ds.use_float32 else torch.float64,
        device=run_device,
    )
    mlp_cfg = CommunityMLPConfig(
        epochs=args.mlp_epochs,
        device=run_device,
        num_threads=1,
    )

    runs = []
    for seed in args.seeds:
        _seed_everything(seed)
        tf0 = time.perf_counter()
        res = fit_thnt(snapshots_csr, ds.rank, config=cfg, seed=seed)
        t_fit = time.perf_counter() - tf0

        tm0 = time.perf_counter()
        preds, diag = infer_communities(res.h, snapshots_csr, ds.communities, config=mlp_cfg, seed=seed)
        t_mlp = time.perf_counter() - tm0

        scores = evaluate_predictions(snapshots_csr, ground_truth, preds)
        total_sec = t_fit + t_mlp
        runs.append(
            {
                "seed": int(seed),
                "iterations": int(res.iterations),
                "diagnostics": diag,
                "scores": scores,
                "times_sec": {"load": t_load, "fit": t_fit, "mlp": t_mlp, "total": total_sec},
            }
        )
        print(
            f"  {ds.name} ({run_device}) seed={seed} M={ds.communities} iters={res.iterations} | "
            f"NMI={scores['NMI']:.4f} Pur={scores['Purity']:.4f} F1={scores['F1']:.4f} Q={scores['Modularity']:.4f} | "
            f"fit={t_fit:.2f}s mlp={t_mlp:.2f}s tot={total_sec:.2f}s",
            flush=True,
        )

    summary = {
        "dataset": ds.name,
        "device": run_device,
        "nodes": ds.nodes,
        "times": ds.times,
        "communities": ds.communities,
        "rank": ds.rank,
        "metrics": {m: _summarize([r["scores"][m] for r in runs]) for m in METRIC_NAMES},
        "times_sec": {k: _summarize([r["times_sec"][k] for r in runs]) for k in runs[0]["times_sec"]},
    }
    return {"summary": summary, "runs": runs}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate THNT on dynamic network benchmarks.")
    parser.add_argument("--datasets", nargs="+", choices=[d.name for d in DATASETS], default=[d.name for d in DATASETS])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--mlp-epochs", type=int, default=600)
    parser.add_argument("--jaccard-gamma", type=float, default=0.25)
    parser.add_argument("--top-p", type=int, default=20)
    parser.add_argument("--window-m", type=int, default=4)
    parser.add_argument("--mask-direct-edges", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "results.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selected = set(args.datasets)
    report = {
        "config": {
            "seeds": list(args.seeds),
            "jaccard_gamma": float(args.jaccard_gamma),
            "top_p": int(args.top_p),
            "window_m": int(args.window_m),
            "mask_direct_edges": bool(args.mask_direct_edges),
            "mlp_epochs": int(args.mlp_epochs),
            "device": args.device,
        },
        "datasets": {},
    }
    for ds in DATASETS:
        if ds.name in selected:
            print(f"=== Evaluating THNT on {ds.name} (M={ds.communities}, {len(args.seeds)} seeds) ===", flush=True)
            report["datasets"][ds.name] = evaluate_dataset(ds, args)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nSaved evaluation report to: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
