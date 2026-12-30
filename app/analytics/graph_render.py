"""Dependency-free rendering of a saved graph snapshot.

The tracing and investigation pages draw the graph interactively with
Cytoscape.js in the browser.  An exported report has no browser, so this module
reproduces the same graph deterministically:

* :func:`layout` places the stored nodes on concentric rings by hop distance and
  returns plain coordinates;
* :func:`render_svg` writes a self-contained SVG string.

The layout is *presentational only* — it invents no facts about the data.  Node
colours mirror the interactive view (published label colour, risk-band border)
so a reader recognises the same graph, and the seed and suspicious nodes are
marked exactly as the snapshot records them.
"""

from __future__ import annotations

import math
from xml.sax.saxutils import escape

# Default canvas, tuned for one page of a portrait PDF.
WIDTH = 900
HEIGHT = 600
MARGIN = 56
SEED_NODE_RADIUS = 9
NODE_RADIUS = 6.5

_UPSTREAM = "upstream"
_DOWNSTREAM = "downstream"

LABEL_COLORS = {
    "illicit": "#f43f5e",
    "licit": "#22c55e",
    "unknown": "#64719a",
}
RISK_BORDERS = {
    "high": "#f43f5e",
    "medium": "#f59e0b",
    "low": "#22c55e",
}


def _hop(node: dict) -> int:
    try:
        return int(node.get("hop") or 0)
    except (TypeError, ValueError):
        return 0


def _radius(node: dict) -> float:
    if _hop(node) == 0:
        return SEED_NODE_RADIUS
    if node.get("kind") == "address":
        return NODE_RADIUS - 1.0
    return NODE_RADIUS


def node_color(node: dict) -> str:
    """Fill colour, matching the interactive view's published-label palette."""
    return LABEL_COLORS.get(node.get("dataset_label"), LABEL_COLORS["unknown"])


def node_border(node: dict) -> str:
    """Border colour: a suspicious node is highlighted, else its risk band."""
    if node.get("suspicious"):
        return "#facc15"
    return RISK_BORDERS.get(node.get("risk_category"), "#7e94d2")


def node_label(node: dict) -> str:
    text = node.get("label") or node.get("full") or node.get("id") or ""
    return str(text)


def layout(snapshot: dict, *, width: int = WIDTH, height: int = HEIGHT) -> dict:
    """Return ``{"nodes": [...], "edges": [...]}`` with pixel coordinates.

    Nodes are grouped by hop distance and placed on concentric rings (the seed
    sits at the centre).  A single ring of nodes is spread over a circle so the
    picture does not collapse to a point.
    """
    nodes = list(snapshot.get("nodes") or [])
    edges = list(snapshot.get("edges") or [])

    by_hop: dict[int, list[dict]] = {}
    for node in nodes:
        by_hop.setdefault(_hop(node), []).append(node)

    levels = sorted(by_hop)
    centre_x, centre_y = width / 2.0, height / 2.0
    max_radius = max(40.0, min(width, height) / 2.0 - MARGIN)

    placed: dict[str, dict] = {}
    for index, level in enumerate(levels):
        ring = by_hop[level]
        if len(levels) == 1:
            ring_radius = max_radius * 0.62
        elif index == 0:
            ring_radius = 0.0
        else:
            ring_radius = max_radius * (index / (len(levels) - 1))

        count = len(ring)
        for position, node in enumerate(ring):
            if ring_radius == 0.0 or count == 1 and index == 0:
                x, y = centre_x, centre_y
            else:
                angle = (2.0 * math.pi * position / count) - (math.pi / 2.0)
                x = centre_x + ring_radius * math.cos(angle)
                y = centre_y + ring_radius * math.sin(angle)
            placed[str(node.get("id"))] = {
                "id": node.get("id"),
                "label": node_label(node),
                "x": round(x, 2),
                "y": round(y, 2),
                "radius": _radius(node),
                "color": node_color(node),
                "border": node_border(node),
                "suspicious": bool(node.get("suspicious")),
                "seed": _hop(node) == 0,
                "kind": node.get("kind"),
                "hop": _hop(node),
            }

    drawn_edges = []
    for edge in edges:
        source = placed.get(str(edge.get("source")))
        target = placed.get(str(edge.get("target")))
        if source is None or target is None:
            continue
        drawn_edges.append(
            {
                "source": source["id"],
                "target": target["id"],
                "x1": source["x"],
                "y1": source["y"],
                "x2": target["x"],
                "y2": target["y"],
                "dashed": bool(edge.get("estimated")),
                "color": "#8b98bb" if edge.get("estimated") else "#5b78c9",
                "width": _edge_width(edge.get("value_sats")),
            }
        )

    return {
        "width": width,
        "height": height,
        "nodes": list(placed.values()),
        "edges": drawn_edges,
    }


def _edge_width(value_sats) -> float:
    try:
        value = float(value_sats)
    except (TypeError, ValueError):
        return 1.2
    if value <= 0:
        return 1.2
    return round(min(5.0, 1.0 + math.log10(value + 1.0)), 2)


def render_svg(snapshot: dict, *, width: int = WIDTH, height: int = HEIGHT, title: str = "") -> str:
    """Return a standalone SVG document for a saved graph snapshot."""
    drawing = layout(snapshot, width=width, height=height)
    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Cryptocurrency transaction graph snapshot">'
    )
    parts.append(f'<rect width="{width}" height="{height}" fill="#0b1220"/>')
    if title:
        parts.append(
            f'<text x="{MARGIN / 2}" y="26" fill="#dfe6ff" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="15">{escape(str(title))}</text>'
        )

    for edge in drawing["edges"]:
        dash = ' stroke-dasharray="5,4"' if edge["dashed"] else ""
        parts.append(
            f'<line x1="{edge["x1"]}" y1="{edge["y1"]}" x2="{edge["x2"]}" y2="{edge["y2"]}" '
            f'stroke="{edge["color"]}" stroke-width="{edge["width"]}"{dash}/>'
        )

    for node in drawing["nodes"]:
        stroke_width = 3.0 if node["suspicious"] else (2.5 if node["seed"] else 1.2)
        parts.append(
            f'<circle cx="{node["x"]}" cy="{node["y"]}" r="{node["radius"]}" '
            f'fill="{node["color"]}" stroke="{node["border"]}" stroke-width="{stroke_width}"/>'
        )
        parts.append(
            f'<text x="{node["x"]}" y="{round(node["y"] + node["radius"] + 11, 2)}" '
            f'fill="#cbd5f5" font-family="Helvetica,Arial,sans-serif" font-size="8" '
            f'text-anchor="middle">{escape(node["label"])}</text>'
        )

    parts.append(_legend(drawing, width, height))
    parts.append("</svg>")
    return "".join(parts)


def _legend(drawing: dict, width: int, height: int) -> str:
    items = [("#64719a", "no published label"), ("#22c55e", "licit label"), ("#f43f5e", "illicit label")]
    x = MARGIN / 2
    y = height - 20
    chunks = [
        '<text x="{}" y="{}" fill="#8b98bb" font-family="Helvetica,Arial,sans-serif" '
        'font-size="9">Layout is auto-generated from the stored snapshot; it is presentational only.</text>'.format(
            width - MARGIN / 2, 22
        )
    ]
    chunks.append('<text x="{}" y="{}" fill="#8b98bb" font-family="Helvetica,Arial,sans-serif" font-size="9">Legend:</text>'.format(x - 6, y + 3))
    for color, label in items:
        chunks.append(
            f'<circle cx="{x + 48}" cy="{y - 3}" r="4" fill="{color}"/>'
            f'<text x="{x + 56}" y="{y}" fill="#cbd5f5" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="9">{escape(label)}</text>'
        )
        x += 118
    if any(node["suspicious"] for node in drawing["nodes"]):
        chunks.append(
            f'<circle cx="{x + 48}" cy="{y - 3}" r="4" fill="#64719a" stroke="#facc15" stroke-width="2"/>'
            f'<text x="{x + 56}" y="{y}" fill="#cbd5f5" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="9">flagged by tracing</text>'
        )
    return "".join(chunks)


__all__ = ["HEIGHT", "WIDTH", "layout", "node_border", "node_color", "node_label", "render_svg"]
