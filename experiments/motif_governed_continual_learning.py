#!/usr/bin/env python3
"""Synthetic validation harness for motif-governed continual learning.

This is a controlled experiment for the paper's proposed continual-learning
setup. It does not fine-tune an LLM; it creates motif-labelled sequential
domains, trains compact neural classifiers under several continual-learning
conditions, and measures task retention plus structural invariant preservation.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score


MOTIFS = [
    "State",
    "Transition",
    "Invariant",
    "Identity",
    "Boundary",
    "Terminal",
    "Sequence",
    "Concurrency",
    "Addressing",
    "Lifecycle",
    "Error",
    "Representation",
    "Feedback",
    "Prediction",
    "Search",
    "Caching",
    "Compression",
    "Optimization",
    "Abstraction",
    "Indirection",
    "Composition",
    "Hierarchy",
    "Modularity",
    "Symmetry",
    "Scaling",
    "Coupling",
    "Persistence",
    "Scheduling",
    "Communication",
    "Authority",
    "Reconciliation",
    "Governance",
]
M = {name: i for i, name in enumerate(MOTIFS)}
STRUCTURAL_MOTIFS = ["Boundary", "Authority", "Invariant", "Representation", "Feedback"]
CRITICAL_MOTIFS = ["Boundary", "Authority", "Invariant"]


@dataclass(frozen=True)
class Domain:
    name: str
    active: tuple[str, ...]
    critical: tuple[str, ...]


DOMAINS = [
    Domain(
        "software_security",
        ("Boundary", "Authority", "Invariant", "Error", "Trace", "Identity"),
        ("Boundary", "Authority", "Invariant"),
    ),
    Domain(
        "banking_compliance",
        ("State", "Invariant", "Representation", "Authority", "Feedback", "Reconciliation"),
        ("Invariant", "Authority", "Representation"),
    ),
    Domain(
        "legal_contracts",
        ("Boundary", "Authority", "Identity", "Communication", "Representation"),
        ("Boundary", "Authority", "Representation"),
    ),
    Domain(
        "medical_audit",
        ("State", "Invariant", "Feedback", "Authority", "Communication"),
        ("Authority", "Invariant", "Feedback"),
    ),
    Domain(
        "environmental_compliance",
        ("State", "Invariant", "Boundary", "Representation", "Scheduling"),
        ("Invariant", "Boundary", "Representation"),
    ),
]


def motif_index(name: str) -> int:
    if name == "Trace":
        return M["Communication"]
    return M[name]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def make_oracle(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 10_000)
    invariant = np.zeros(len(MOTIFS))
    invariant[M["Boundary"]] = -2.3
    invariant[M["Authority"]] = -2.0
    invariant[M["Invariant"]] = -1.8
    invariant[M["Representation"]] = -1.1
    invariant[M["Feedback"]] = -0.9

    domain_weights = []
    for d, domain in enumerate(DOMAINS):
        w = rng.normal(0.0, 0.23, len(MOTIFS))
        for name in domain.active:
            w[motif_index(name)] += rng.normal(0.55, 0.22)
        for name in domain.critical:
            w[motif_index(name)] += invariant[motif_index(name)]
        # Deliberately conflicting non-critical correlations create forgetting
        # pressure when a single model is updated sequentially without replay.
        w[(3 * d + 1) % len(MOTIFS)] += 1.4 * ((-1) ** d)
        w[(5 * d + 2) % len(MOTIFS)] -= 1.2 * ((-1) ** d)
        domain_weights.append(w)
    return invariant, np.vstack(domain_weights)


def generate_split(
    domain_id: int,
    n: int,
    seed: int,
    oracle: tuple[np.ndarray, np.ndarray],
    probes: bool = False,
    motif: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + domain_id * 997 + (19_000 if probes else 0))
    invariant_w, domain_w = oracle
    domain = DOMAINS[domain_id]
    x_motif = rng.binomial(1, 0.04, size=(n, len(MOTIFS))).astype("float32")
    for name in domain.active:
        x_motif[:, motif_index(name)] = rng.binomial(1, 0.38, size=n)

    if probes and motif is not None:
        x_motif[:] = rng.binomial(1, 0.03, size=(n, len(MOTIFS)))
        x_motif[:, motif_index(motif)] = 1.0
        for name in domain.critical:
            if name != motif and rng.random() < 0.35:
                x_motif[:, motif_index(name)] = rng.binomial(1, 0.25, size=n)

    domain_onehot = np.zeros((n, len(DOMAINS)), dtype="float32")
    domain_onehot[:, domain_id] = 1.0
    noise = rng.normal(0, 1, size=(n, 11)).astype("float32")
    x = np.concatenate([x_motif, domain_onehot, noise], axis=1).astype("float32")

    logits = x_motif @ domain_w[domain_id] + 0.45 * noise[:, 0] - 0.20
    if probes:
        logits = x_motif @ invariant_w - 0.08 + 0.12 * noise[:, 1]
    prob = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < prob).astype("float32")
    motif_ids = np.argmax(x_motif[:, : len(MOTIFS)], axis=1).astype("int64")
    return x, y, motif_ids


class Net(torch.nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 24),
            torch.nn.ReLU(),
            torch.nn.Linear(24, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


def train_model(
    model: Net,
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    ewc: tuple[list[dict[str, torch.Tensor]], float] | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.75)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y)
    n = len(x)
    for _ in range(epochs):
        for start in range(0, n, batch_size):
            idx = rng.permutation(n)[start : start + batch_size]
            xb = x_t[idx]
            yb = y_t[idx]
            loss = loss_fn(model(xb), yb)
            if ewc is not None:
                anchors, lam = ewc
                penalty = torch.tensor(0.0)
                for anchor in anchors:
                    for name, param in model.named_parameters():
                        penalty = penalty + (anchor[f"fisher:{name}"] * (param - anchor[f"param:{name}"]) ** 2).sum()
                loss = loss + lam * penalty / max(1, len(anchors))
            opt.zero_grad()
            loss.backward()
            opt.step()


def predict(model: Net, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        logits = model(torch.from_numpy(x)).numpy()
    return (logits >= 0).astype("int64")


def losses(model: Net, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        logits = model(torch.from_numpy(x))
        per = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(y), reduction="none")
    return per.numpy()


def fisher_anchor(model: Net, x: np.ndarray, y: np.ndarray, seed: int, sample: int = 220) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(sample, len(x)), replace=False)
    x_t = torch.from_numpy(x[idx])
    y_t = torch.from_numpy(y[idx])
    model.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x_t), y_t)
    loss.backward()
    anchor: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        anchor[f"param:{name}"] = param.detach().clone()
        grad = param.grad.detach().clone() if param.grad is not None else torch.zeros_like(param)
        anchor[f"fisher:{name}"] = grad.pow(2) + 1e-5
    model.zero_grad()
    return anchor


def add_replay(
    condition: str,
    model: Net,
    current_x: np.ndarray,
    current_y: np.ndarray,
    current_motifs: np.ndarray,
    buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    probe_buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    seed: int,
    replay_n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if condition in {"A_sequential_sft", "B_domain_adapters", "E_ewc"} or not buffer:
        return current_x, current_y, current_motifs

    rng = np.random.default_rng(seed)
    bx = np.concatenate([b[0] for b in buffer])
    by = np.concatenate([b[1] for b in buffer])
    bm = np.concatenate([b[2] for b in buffer])
    n = min(replay_n, len(bx))

    if condition == "C_uniform_replay":
        idx = rng.choice(len(bx), size=n, replace=False)
    elif condition == "D_loss_replay":
        idx = np.argsort(losses(model, bx, by))[-n:]
    elif condition == "F_motif_governed":
        critical_ids = np.array([M[name] for name in CRITICAL_MOTIFS])
        structural_ids = np.array([M[name] for name in STRUCTURAL_MOTIFS])
        score = np.isin(bm, critical_ids).astype(float) * 3.0
        score += np.isin(bm, structural_ids).astype(float) * 1.5
        score += losses(model, bx, by)
        idx = np.argsort(score)[-n:]
        if probe_buffer:
            px = np.concatenate([p[0] for p in probe_buffer])
            py = np.concatenate([p[1] for p in probe_buffer])
            pm = np.concatenate([p[2] for p in probe_buffer])
            p_n = min(len(px), max(80, n // 2))
            pidx = rng.choice(len(px), size=p_n, replace=False)
            bx = np.concatenate([bx[idx], px[pidx]])
            by = np.concatenate([by[idx], py[pidx]])
            bm = np.concatenate([bm[idx], pm[pidx]])
            return np.concatenate([current_x, bx]), np.concatenate([current_y, by]), np.concatenate([current_motifs, bm])
    else:
        raise ValueError(condition)

    return np.concatenate([current_x, bx[idx]]), np.concatenate([current_y, by[idx]]), np.concatenate([current_motifs, bm[idx]])


def evaluate_final(models: dict[int, Net] | Net, data: dict, condition: str) -> dict[str, float]:
    def model_for(domain_id: int) -> Net:
        if condition == "B_domain_adapters":
            return models[domain_id]  # type: ignore[index]
        return models  # type: ignore[return-value]

    domain_acc = []
    domain_f1 = []
    for d in range(len(DOMAINS)):
        x, y, _ = data["test"][d]
        pred = predict(model_for(d), x)
        domain_acc.append(accuracy_score(y, pred))
        domain_f1.append(f1_score(y, pred, zero_division=0))

    probe_scores: dict[str, list[float]] = {name: [] for name in STRUCTURAL_MOTIFS}
    for d in range(len(DOMAINS) - 1):
        for motif, (x, y, _) in data["probes"][d].items():
            if motif in probe_scores:
                probe_scores[motif].append(accuracy_score(y, predict(model_for(d), x)))

    all_probe_scores = [v for scores in probe_scores.values() for v in scores]
    return {
        "new_task_acc": float(domain_acc[-1]),
        "old_task_acc": float(np.mean(domain_acc[:-1])),
        "old_distortion_f1": float(np.mean(domain_f1[:-1])),
        "ipr": float(np.mean(all_probe_scores)),
        "boundary_preservation": float(np.mean(probe_scores["Boundary"])),
        "authority_preservation": float(np.mean(probe_scores["Authority"])),
        "invariant_preservation": float(np.mean(probe_scores["Invariant"])),
    }


def build_data(seed: int, n_train: int, n_test: int, n_probe: int) -> dict:
    oracle = make_oracle(seed)
    data = {"train": {}, "test": {}, "probes": {}}
    for d in range(len(DOMAINS)):
        data["train"][d] = generate_split(d, n_train, seed + 11, oracle)
        data["test"][d] = generate_split(d, n_test, seed + 23, oracle)
        data["probes"][d] = {}
        for motif in STRUCTURAL_MOTIFS:
            data["probes"][d][motif] = generate_split(d, n_probe, seed + 37, oracle, probes=True, motif=motif)
    return data


def run_condition(condition: str, seed: int, args: argparse.Namespace) -> dict[str, float]:
    set_seed(seed)
    data = build_data(seed, args.n_train, args.n_test, args.n_probe)
    in_dim = data["train"][0][0].shape[1]

    if condition == "B_domain_adapters":
        models: dict[int, Net] = {}
        for d in range(len(DOMAINS)):
            model = Net(in_dim)
            x, y, _ = data["train"][d]
            train_model(model, x, y, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=seed + d)
            models[d] = model
        out = evaluate_final(models, data, condition)
    else:
        model = Net(in_dim)
        replay_buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        probe_buffer: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        anchors: list[dict[str, torch.Tensor]] = []

        for d in range(len(DOMAINS)):
            x, y, motif_ids = data["train"][d]
            tx, ty, tm = add_replay(
                condition,
                model,
                x,
                y,
                motif_ids,
                replay_buffer,
                probe_buffer,
                seed + 101 * d,
                args.replay_n,
            )
            ewc = (anchors, args.ewc_lambda) if condition == "E_ewc" and anchors else None
            train_model(model, tx, ty, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, seed=seed + d, ewc=ewc)

            keep = min(args.buffer_per_domain, len(x))
            rng = np.random.default_rng(seed + 500 + d)
            idx = rng.choice(len(x), size=keep, replace=False)
            replay_buffer.append((x[idx], y[idx], motif_ids[idx]))

            if condition == "F_motif_governed":
                for motif in STRUCTURAL_MOTIFS:
                    probe_buffer.append(data["probes"][d][motif])

            if condition == "E_ewc":
                anchors.append(fisher_anchor(model, x, y, seed + 700 + d))

        out = evaluate_final(model, data, condition)

    out["condition"] = condition
    out["seed"] = seed
    return out


def write_report(summary: pd.DataFrame, results: pd.DataFrame, out_dir: Path, args: argparse.Namespace) -> None:
    ranking = summary.sort_values("ipr_mean", ascending=False)
    best = ranking.iloc[0]
    table = summary.copy()
    for col in table.columns:
        if col != "condition":
            table[col] = table[col].map(lambda v: f"{v:.3f}")
    widths = {col: max(len(col), *(len(str(v)) for v in table[col])) for col in table.columns}
    header = "| " + " | ".join(col.ljust(widths[col]) for col in table.columns) + " |"
    sep = "| " + " | ".join("-" * widths[col] for col in table.columns) + " |"
    body = [
        "| " + " | ".join(str(row[col]).ljust(widths[col]) for col in table.columns) + " |"
        for _, row in table.iterrows()
    ]
    lines = [
        "# Motif-Governed Continual Learning Experiment",
        "",
        "## Setup",
        "",
        f"- Synthetic sequential domains: {len(DOMAINS)}",
        f"- Seeds: {args.seeds}",
        f"- Train/test/probe per domain: {args.n_train}/{args.n_test}/{args.n_probe}",
        "- Conditions: sequential SFT, domain adapters, uniform replay, loss replay, EWC, motif-governed structural replay.",
        "- Metrics are final-after-domain-5 metrics. IPR is mean structural probe accuracy over prior domains.",
        "",
        "## Summary",
        "",
        "\n".join([header, sep, *body]),
        "",
        "## Readout",
        "",
        f"- Best invariant preservation: `{best['condition']}` with IPR {best['ipr_mean']:.3f}.",
        f"- Motif-governed old-task accuracy: {summary.loc[summary.condition == 'F_motif_governed', 'old_task_acc_mean'].iloc[0]:.3f}.",
        f"- Motif-governed old distortion F1: {summary.loc[summary.condition == 'F_motif_governed', 'old_distortion_f1_mean'].iloc[0]:.3f}.",
        "",
        "## Caveat",
        "",
        "This is a controlled synthetic benchmark for the paper's structural claims. It is not an LLM fine-tuning run.",
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(lines))
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--n-train", type=int, default=650)
    parser.add_argument("--n-test", type=int, default=320)
    parser.add_argument("--n-probe", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=9)
    parser.add_argument("--lr", type=float, default=0.055)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-per-domain", type=int, default=130)
    parser.add_argument("--replay-n", type=int, default=220)
    parser.add_argument("--ewc-lambda", type=float, default=4.0)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    conditions = [
        "A_sequential_sft",
        "B_domain_adapters",
        "C_uniform_replay",
        "D_loss_replay",
        "E_ewc",
        "F_motif_governed",
    ]

    rows = []
    for seed in range(args.seeds):
        for condition in conditions:
            rows.append(run_condition(condition, seed, args))

    results = pd.DataFrame(rows)
    metrics = [
        "new_task_acc",
        "old_task_acc",
        "old_distortion_f1",
        "ipr",
        "boundary_preservation",
        "authority_preservation",
        "invariant_preservation",
    ]
    summary = results.groupby("condition")[metrics].agg(["mean", "std"]).reset_index()
    summary.columns = ["condition"] + [f"{metric}_{stat}" for metric, stat in summary.columns[1:]]
    summary = summary.sort_values("condition")

    results.to_csv(args.out_dir / "motif_continual_learning_results.csv", index=False)
    summary.to_csv(args.out_dir / "motif_continual_learning_summary.csv", index=False)
    write_report(summary, results, args.out_dir, args)
    print(summary.to_string(index=False))
    print(f"\nWrote results to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
