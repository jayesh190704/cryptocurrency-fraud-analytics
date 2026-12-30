"""Clearly-labelled synthetic dataset generator (TEST ONLY).

Real Elliptic data cannot be bundled with the project, so this module can
produce a small, deterministic dataset in the *same file layout* the real
adapters expect.  It exists purely so the ingestion pipeline, the graph layer
and the ML layer can be exercised end-to-end without shipping real records.

Guarantees:

* **Deterministic** — the same ``seed`` always produces the same files.
* **Clearly marked** — a ``manifest.json`` records ``"synthetic": true`` and the
  generator parameters, and every id is prefixed ``SYN-``.
* **Never mixed with real data** — the ingestion service stores these imports
  with ``source='synthetic'`` and ``is_synthetic=True`` so the UI can label them.

The generated graph contains a planted "fraud chain": a small group of linked
transactions whose feature vectors are drawn from a shifted distribution, so the
tracing and detection phases have a genuine (if artificial) pattern to recover.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

SYNTHETIC_PREFIX = "SYN"
MANIFEST_NAME = "manifest.json"


def generate(
    output_dir: str | Path,
    *,
    n_transactions: int = 400,
    n_features: int = 20,
    n_time_steps: int = 10,
    illicit_ratio: float = 0.12,
    unlabelled_ratio: float = 0.15,
    chain_length: int = 8,
    seed: int = 42,
) -> dict:
    """Create a synthetic dataset directory and return its metadata.

    Files written (base-Elliptic layout):
    ``transactions.csv`` (``txId,time_step,f1..fN``), ``labels.csv``
    (``txId,class``) and ``edges.csv`` (``txId1,txId2``).
    """
    if n_transactions < 2:
        raise ValueError("n_transactions must be at least 2.")
    if not 0.0 <= illicit_ratio < 1.0:
        raise ValueError("illicit_ratio must be in [0, 1).")

    rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    txids = [f"{SYNTHETIC_PREFIX}-{i:06d}" for i in range(n_transactions)]
    time_steps = rng.integers(1, n_time_steps + 1, size=n_transactions).tolist()

    n_illicit = max(1, int(n_transactions * illicit_ratio))
    n_unlabelled = int(n_transactions * unlabelled_ratio)

    # --- Planted fraud chain: the first ``chain_length`` ids are illicit and
    # linked in sequence; their features are shifted so they are separable.
    chain = txids[:chain_length]
    illicit_ids = set(chain)
    remaining_illicit = max(0, n_illicit - len(chain))
    if remaining_illicit:
        candidates = txids[chain_length:]
        picked = rng.choice(len(candidates), size=min(remaining_illicit, len(candidates)), replace=False)
        illicit_ids.update(candidates[i] for i in np.atleast_1d(picked))

    # --- Feature matrix ---
    features = rng.normal(0.0, 1.0, size=(n_transactions, n_features)).astype(np.float32)
    illicit_mask = np.array([txid in illicit_ids for txid in txids])
    if illicit_mask.any():
        shift = np.zeros(n_features, dtype=np.float32)
        shift[: max(1, n_features // 4)] = 2.5  # shift a quarter of the dimensions
        features[illicit_mask] += shift

    # --- Write transaction features ---
    _write_transactions(output_dir / "transactions.csv", txids, time_steps, features)

    # --- Write labels (illicit = 1, licit = 2, blank/unknown omitted) ---
    label_rows = []
    for index, txid in enumerate(txids):
        if txid in illicit_ids:
            label_rows.append((txid, 1))
        elif index < n_transactions - n_unlabelled:
            label_rows.append((txid, 2))
        # the remainder stay unlabelled on purpose
    _write_labels(output_dir / "labels.csv", label_rows)

    # --- Write edges: planted chain + random links ---
    edges = []
    for left, right in zip(chain, chain[1:]):
        edges.append((left, right))
    extra_edges = max(0, n_transactions // 2)
    for _ in range(extra_edges):
        source = txids[int(rng.integers(0, n_transactions))]
        target = txids[int(rng.integers(0, n_transactions))]
        if source != target:
            edges.append((source, target))
    _write_edges(output_dir / "edges.csv", edges)

    metadata = {
        "synthetic": True,
        "warning": "Generated test fixture. Not real blockchain data and not a fraud label source.",
        "seed": seed,
        "n_transactions": n_transactions,
        "n_features": n_features,
        "n_time_steps": n_time_steps,
        "n_edges": len(edges),
        "labels": {
            "illicit": len(illicit_ids),
            "licit": sum(1 for _, value in label_rows if value == 2),
            "unknown": n_transactions - len(label_rows),
        },
        "planted_chain": chain,
        "files": {
            "transactions": "transactions.csv",
            "labels": "labels.csv",
            "edges": "edges.csv",
        },
    }
    (output_dir / MANIFEST_NAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _write_transactions(path: Path, txids, time_steps, features: np.ndarray) -> None:
    header = ["txId", "time_step"] + [f"f{i + 1}" for i in range(features.shape[1])]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for index, txid in enumerate(txids):
            row = [txid, time_steps[index]] + [f"{value:.6f}" for value in features[index]]
            writer.writerow(row)


def _write_labels(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["txId", "class"])
        writer.writerows(rows)


def _write_edges(path: Path, edges) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["txId1", "txId2"])
        writer.writerows(edges)
