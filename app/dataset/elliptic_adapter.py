"""Adapter for the base Elliptic Bitcoin transaction dataset.

The published release consists of three files (names vary slightly between
mirrors, which is why discovery is pattern-based):

``*txs_features.csv``
    Header-less CSV.  Column 1 = transaction id, column 2 = time step,
    columns 3..167 = 165 anonymised features.
``*txs_classes.csv``
    ``txId,class`` where class is 1 = illicit, 2 = licit, 3 = unknown.
``*txs_edgelist.csv``
    ``txId1,txId2`` directed transaction→transaction edges.

The release contains no address information and no monetary values, so the
loader must not manufacture either.
"""

from __future__ import annotations

from app.dataset.base_adapter import DatasetAdapter

SOURCE = "elliptic"


class EllipticAdapter(DatasetAdapter):
    """Reads the base Elliptic transaction dataset."""

    name = "elliptic"
    source = SOURCE
    provides_addresses = False

    def file_patterns(self) -> dict[str, tuple[list[str], tuple[str, ...]]]:
        # ``addr`` is excluded so an Elliptic++ directory placed alongside the
        # base release never causes the address files to be picked up here.
        # Generic names (``transactions`` / ``labels`` / ``edges``) are accepted
        # too, so re-labelled or hand-assembled uploads still resolve.
        exclude = ("addr", "wallet")
        return {
            "transactions": (
                ["txs_features", "tx_features", "txfeatures", "txsfeature", "features", "transactions"],
                exclude,
            ),
            "labels": (
                ["txs_classes", "tx_classes", "txclasses", "txsclass", "classes", "labels"],
                exclude,
            ),
            "edges": (
                ["txs_edgelist", "tx_edgelist", "txedgelist", "edgelist", "edges"],
                exclude,
            ),
        }
