"""Adapter for the Elliptic++ Bitcoin address dataset.

Elliptic++ extends the base Elliptic release with address (wallet) level data.
Its release layout is::

``txs_features.csv`` / ``txs_classes.csv`` / ``txs_edgelist.csv``
    Identical in role to the base release (transaction id / time step /
    anonymised features, ``txId,class`` labels, ``txId1,txId2`` edges).
``wallets_features.csv``
    Address-level features: an address column, an optional time step and
    anonymised feature columns.
``wallets_classes.csv``
    ``address,class`` labels.
``AddrAddr_edgelist.csv``
    Directed ``address1,address2`` edges.

Releases differ in exact file names and column headers, so every file is
*inspected* on load and columns are resolved by alias rather than assumed.  The
adapter reuses the base transaction logic and only adds address handling.
"""

from __future__ import annotations

import csv
from typing import Iterator

import numpy as np
import pandas as pd

from app.dataset.base_adapter import (
    ADDRESS_ALIASES,
    IDENTIFIER_ALIASES,
    TIMESTEP_ALIASES,
    DatasetAdapter,
)
from app.dataset.validation import (
    DatasetValidationError,
    find_index,
    normalise_name,
)

SOURCE = "elliptic_plus"


class EllipticPlusAdapter(DatasetAdapter):
    """Reads the Elliptic++ transaction *and* address data."""

    name = "elliptic_plus"
    source = SOURCE
    provides_addresses = True

    def file_patterns(self) -> dict[str, tuple[list[str], tuple[str, ...]]]:
        wallet = ("wallet", "addr", "address")
        return {
            # --- transaction level (same roles as the base release) ---
            "transactions": (
                ["txs_features", "tx_features", "txfeatures", "features", "transactions"],
                wallet,
            ),
            "labels": (
                ["txs_classes", "tx_classes", "txclasses", "classes", "labels"],
                wallet,
            ),
            "edges": (
                ["txs_edgelist", "tx_edgelist", "txedgelist", "edgelist", "edges"],
                wallet + ("addraddr", "addr_addr"),
            ),
            # --- address level ---
            "addresses": (
                ["wallets_features", "wallet_features", "addresses_features", "addr_features", "wallets"],
                ("classes", "edgelist", "address_classes"),
            ),
            "address_labels": (
                ["wallets_classes", "wallet_classes", "addresses_classes", "addr_classes"],
                ("features", "edgelist"),
            ),
            "address_edges": (
                ["addraddr", "addr_addr", "addresses_edgelist", "addr_edgelist", "wallet_edgelist"],
                (),
            ),
        }

    # ------------------------------------------------------------------
    # Address stream
    # ------------------------------------------------------------------
    def iter_address_chunks(self, chunksize: int = 20000) -> Iterator[dict]:
        """Yield address feature blocks.

        Each block is ``{"addresses", "time_steps", "features", "feature_names"}``.
        """
        path = self.files.get("addresses")
        if path is None:
            return

        # The address id column may itself be named ``address`` / ``addr`` etc.
        header_present = self.has_header(path, ADDRESS_ALIASES + TIMESTEP_ALIASES)
        delimiter = self._delimiter(path)
        reader = pd.read_csv(
            path,
            header=0 if header_present else None,
            chunksize=chunksize,
            low_memory=False,
            delimiter=delimiter,
            encoding="utf-8-sig" if header_present else "utf-8",
        )

        for chunk in reader:
            if header_present:
                header = [str(c) for c in chunk.columns]
                address_col = self._resolve_address_column(header)
                time_index = find_index(header, TIMESTEP_ALIASES)
                time_col = header[time_index] if time_index is not None else None
                skip = {header.index(address_col)} | ({time_index} if time_index is not None else set())
                feature_cols = [c for position, c in enumerate(header) if position not in skip]
                feature_names = [str(c) for c in feature_cols]
            else:
                columns = list(chunk.columns)
                if not columns:
                    continue
                address_col, time_col = columns[0], None
                feature_cols = columns[1:] if len(columns) > 1 else []
                feature_names = [f"f{i + 1}" for i in range(len(feature_cols))]

            addresses = [self.as_id(value) for value in chunk[address_col].tolist()]
            if time_col is not None:
                time_steps = [self.as_int(value) for value in chunk[time_col].tolist()]
            else:
                time_steps = [-1] * len(addresses)

            if feature_cols:
                matrix = (
                    chunk[feature_cols]
                    .apply(pd.to_numeric, errors="coerce")
                    .to_numpy(dtype=np.float32, copy=True)
                )
            else:
                matrix = np.empty((len(addresses), 0), dtype=np.float32)

            yield {
                "addresses": addresses,
                "time_steps": time_steps,
                "features": matrix,
                "feature_names": feature_names,
            }

    def read_address_labels(self) -> tuple[dict[str, str], dict[str, int]]:
        """Return ``({address: label}, counts)`` for the address label file."""
        path = self.files.get("address_labels")
        counts = {"illicit": 0, "licit": 0, "unknown": 0, "rows": 0}
        if path is None:
            return {}, counts

        header_present = self.has_header(path, ADDRESS_ALIASES + ("class", "label"))
        labels: dict[str, str] = {}
        delimiter = self._delimiter(path)

        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter)
            first = next(reader, None)
            if first is None:
                return {}, counts

            if header_present:
                id_index = find_index(first, ADDRESS_ALIASES + IDENTIFIER_ALIASES)
                label_index = find_index(first, ("class", "label", "cls", "category", "type"))
                if id_index is None or label_index is None:
                    raise DatasetValidationError(
                        f"Address label header could not be resolved: {first}"
                    )
            else:
                id_index, label_index = 0, 1
                labels[self.as_id(first[id_index])] = self.normalise_label(
                    first[label_index] if len(first) > label_index else None
                )

            for row in reader:
                if not row or len(row) <= id_index:
                    continue
                address = self.as_id(row[id_index])
                if not address:
                    continue
                labels[address] = self.normalise_label(
                    row[label_index] if len(row) > label_index else None
                )

        for value in labels.values():
            counts[value] = counts.get(value, 0) + 1
        counts["rows"] = len(labels)
        return labels, counts

    @staticmethod
    def _resolve_address_column(header: list[str]) -> str:
        index = find_index(header, ADDRESS_ALIASES)
        if index is None:
            for position, entry in enumerate(header):
                token = normalise_name(entry)
                if "address" in token or token in {"addr", "wallet"}:
                    index = position
                    break
        if index is None:
            raise DatasetValidationError(
                "Could not identify an address column. "
                f"Inspected header: {header[:12]}{'...' if len(header) > 12 else ''}"
            )
        return header[index]

    def describe(self, report) -> None:
        super().describe(report)
        if "addresses" in self.files:
            report.stat("address_file", self.files["addresses"].name)
