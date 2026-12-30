/* ==========================================================================
   ChainTrace — Graph Visualization page
   Builds a NetworkX graph on the server, renders it with Cytoscape.js and
   provides filtering, node/edge inspection, in-graph search, path finding and
   PNG/SVG export.

   Honesty rules carried into the UI:
     * A dashed edge is a dataset edge (no satoshi value published).
     * Node colour reflects the *stored* dataset label; risk rings reflect a
       *stored* risk assessment.  Nothing is inferred here.
     * Every render shows the server's interpretation notes verbatim.
   ========================================================================== */
(function () {
  "use strict";

  var CONFIG = window.CHAINTRACE_GRAPH || {};
  var cy = null;
  var currentGraph = null;

  var COLORS = {
    illicit: "#f43f5e",
    licit: "#22c55e",
    unknown: "#64719a"
  };
  var RISK_BORDER = { high: "#f43f5e", medium: "#f59e0b", low: "#22c55e" };

  var el = {
    form: document.getElementById("graph-form"),
    type: document.getElementById("g-type"),
    seed: document.getElementById("g-seed"),
    depth: document.getElementById("g-depth"),
    direction: document.getElementById("g-direction"),
    dataset: document.getElementById("g-dataset"),
    source: document.getElementById("g-source"),
    minValue: document.getElementById("g-minvalue"),
    maxNodes: document.getElementById("g-maxnodes"),
    build: document.getElementById("g-build"),

    title: document.getElementById("graph-title"),
    layout: document.getElementById("g-layout"),
    find: document.getElementById("g-find"),
    status: document.getElementById("graph-status"),
    busy: document.getElementById("graph-busy"),
    inspector: document.getElementById("inspector"),
    inspectorHint: document.getElementById("inspector-hint"),
    metrics: document.getElementById("metrics-panel"),
    labelChart: document.getElementById("g-label-chart"),
    edgeChart: document.getElementById("g-edge-chart"),
    notes: document.getElementById("graph-notes"),
    pathFrom: document.getElementById("path-from"),
    pathTo: document.getElementById("path-to"),
    pathRun: document.getElementById("path-run"),
    pathResult: document.getElementById("path-result")
  };

  // ------------------------------------------------------------------ utils
  function esc(value) {
    return String(value === null || value === undefined ? "" : value).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function sats(value) {
    if (value === null || value === undefined) return "—";
    return Number(value).toLocaleString() + " sat";
  }

  function num(value, digits) {
    if (value === null || value === undefined) return "—";
    return Number(value).toFixed(digits === undefined ? 2 : digits);
  }

  function selectedValues(selector) {
    return Array.prototype.slice
      .call(document.querySelectorAll(selector))
      .filter(function (input) { return input.checked; })
      .map(function (input) { return input.value; });
  }

  function download(filename, href) {
    var link = document.createElement("a");
    link.href = href;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  }

  // ------------------------------------------------------------- parameters
  function collectParams(overrides) {
    var labels = selectedValues(".g-label");
    var risks = selectedValues(".g-risk");
    var params = {
      graph_type: el.type.value,
      seed: el.seed.value.trim() || null,
      depth: parseInt(el.depth.value, 10) || 2,
      direction: el.direction.value,
      include_metrics: true
    };
    if (el.dataset.value) params.dataset_id = parseInt(el.dataset.value, 10);
    if (el.source.value.trim()) params.source = el.source.value.trim();
    if (labels.length) params.labels = labels;
    if (risks.length) params.risks = risks;
    if (el.minValue.value !== "") params.min_value_sats = parseInt(el.minValue.value, 10);
    if (el.maxNodes.value !== "") params.max_nodes = parseInt(el.maxNodes.value, 10);
    return Object.assign(params, overrides || {});
  }

  // -------------------------------------------------------------- rendering
  function nodeColor(node) {
    return COLORS[node.kind === "address" && node.dataset_label === "unknown"
      ? "unknown"
      : (node.dataset_label || "unknown")] || COLORS.unknown;
  }

  function buildElements(data) {
    var nodes = (data.nodes || []).map(function (node) {
      return {
        data: {
          id: node.id,
          label: node.label,
          full: node.full,
          kind: node.kind,
          color: nodeColor(node),
          border: RISK_BORDER[node.risk_category] || "rgba(100,116,139,0.55)",
          borderWidth: node.risk_category ? 2.5 : 1.2,
          size: node.kind === "address" ? 26 : 32,
          suspicious: node.suspicious ? 1 : 0
        }
      };
    });
    var edges = (data.edges || []).map(function (edge) {
      return {
        data: {
          id: edge.id,
          source: edge.source,
          target: edge.target,
          estimated: edge.estimated ? 1 : 0,
          lineStyle: edge.estimated ? "dashed" : "solid",
          lineColor: edge.estimated ? "#94a3b8" : "#526a9c",
          width: edge.value_sats ? Math.min(6, 1 + Math.log10(edge.value_sats + 1)) : 1.2,
          label: edge.value_sats ? Math.round(edge.value_sats / 1e3) + "k" : ""
        }
      };
    });
    return nodes.concat(edges);
  }

  var style = [
    {
      selector: "node",
      style: {
        "background-color": "data(color)",
        "border-color": "data(border)",
        "border-width": "data(borderWidth)",
        width: "data(size)",
        height: "data(size)",
        label: "data(label)",
        "font-size": "9px",
        color: "#26324b",
        "text-valign": "bottom",
        "text-margin-y": 3,
        "text-outline-color": "#ffffff",
        "text-outline-width": 2
      }
    },
    { selector: 'node[kind = "address"]', style: { shape: "round-rectangle" } },
    { selector: 'node[kind = "transaction"]', style: { shape: "ellipse" } },
    {
      selector: "node.suspicious",
      style: { "border-color": "#facc15", "border-width": 3.5 }
    },
    {
      selector: "node.found",
      style: { "border-color": "#22d3ee", "border-width": 4, "overlay-color": "#22d3ee", "overlay-opacity": 0.25 }
    },
    {
      selector: "node.selected",
      style: { "border-color": "#7c3aed", "border-width": 4 }
    },
    {
      selector: "edge",
      style: {
        "curve-style": "bezier",
        "line-color": "data(lineColor)",
        "line-style": "data(lineStyle)",
        width: "data(width)",
        "target-arrow-color": "data(lineColor)",
        "target-arrow-shape": "triangle",
        "arrow-scale": 0.8,
        label: "data(label)",
        "font-size": "8px",
        color: "#52617b",
        "text-rotation": "autorotate",
        "text-outline-color": "#ffffff",
        "text-outline-width": 2
      }
    },
    {
      selector: "edge.path",
      style: { "line-color": "#22d3ee", "target-arrow-color": "#22d3ee", width: 3.5, "z-index": 5 }
    }
  ];

  function ensureCy() {
    if (cy) return cy;
    cy = window.cytoscape({
      container: document.getElementById("cy"),
      style: style,
      elements: [],
      wheelSensitivity: 0.2,
      minZoom: 0.1,
      maxZoom: 4
    });
    cy.on("tap", "node", function (event) {
      var node = event.target;
      cy.nodes().removeClass("selected");
      node.addClass("selected");
      renderNodeInspector(currentGraph, node.id());
      el.pathFrom.value = el.pathFrom.value || node.id();
      if (!el.pathTo.value) el.pathTo.value = node.id();
    });
    cy.on("tap", "edge", function (event) {
      renderEdgeInspector(currentGraph, event.target.id());
    });
    cy.on("tap", function (event) {
      if (event.target === cy) {
        cy.nodes().removeClass("selected");
      }
    });
    return cy;
  }

  function runLayout(name) {
    if (!cy) return;
    var options = { name: name || el.layout.value, animate: false, padding: 30, fit: true };
    if (options.name === "cose") {
      options.nodeOverlap = 6;
      options.idealEdgeLength = 70;
      options.numIter = 600;
    }
    if (options.name === "breadthfirst") options.directed = true;
    cy.layout(options).run();
  }

  function renderGraph(data) {
    ensureCy();
    cy.elements().remove();
    cy.add(buildElements(data));
    cy.nodes().filter(function (node) { return node.data("suspicious") === 1; }).addClass("suspicious");
    currentGraph = data;
    runLayout();
    el.title.textContent = (data.graph_type === "address" ? "Address network" : "Transaction network") +
      " · " + data.summary.node_count + " nodes / " + data.summary.edge_count + " edges";
    el.status.hidden = true;
    renderNotes(data);
    renderMetrics(data);
    renderDistributionCharts(data);
    document.getElementById("path-result").innerHTML = "";
  }

  function renderDistributionCharts(data) {
    var charts = window.ChainTraceCharts;
    if (!charts) return;

    var nodes = data.nodes || [];
    var labels = { illicit: 0, licit: 0, unknown: 0 };
    nodes.forEach(function (node) {
      var label = node.dataset_label || "unknown";
      if (Object.prototype.hasOwnProperty.call(labels, label)) labels[label] += 1;
    });

    charts.bars(el.labelChart, {
      labels: ["Illicit", "Licit", "Unknown"],
      values: [labels.illicit, labels.licit, labels.unknown],
      valueFormat: function (value) { return String(Math.round(value)); },
      colorFor: function (label) {
        return label === "Illicit" ? charts.PALETTE.illicit
          : label === "Licit" ? charts.PALETTE.licit : "#64719a";
      }
    });

    var edges = data.edges || [];
    if (!edges.length) {
      charts.emptyNote(el.edgeChart, "No edges were returned for this subgraph.");
      return;
    }
    var estimated = edges.filter(function (edge) { return edge.estimated; }).length;
    charts.bars(el.edgeChart, {
      labels: ["Observed UTXO", "Dataset edge"],
      values: [edges.length - estimated, estimated],
      valueFormat: function (value) { return String(Math.round(value)); },
      colorFor: function (label) {
        return label === "Observed UTXO" ? charts.PALETTE.cyan : charts.PALETTE.purple;
      }
    });
  }

  function renderNotes(data) {
    var notes = (data.notes || []).slice();
    notes.push(data.disclaimer);
    el.notes.innerHTML = notes.map(function (note) { return "<li>" + esc(note) + "</li>"; }).join("");
  }

  function renderMetrics(data) {
    var summary = data.summary || {};
    if (!data.metrics && summary.density === undefined) {
      el.metrics.innerHTML = '<div class="empty-state"><p>Metrics were not computed for this graph.</p></div>';
      return;
    }
    var betweenness = (data.metrics && data.metrics.betweenness) || "computed";
    var tiles = [
      ["Nodes", summary.node_count],
      ["Edges", summary.edge_count],
      ["Components", summary.component_count],
      ["Density", num(summary.density, 3)],
      ["Isolated", summary.isolated_nodes],
      ["Suspicious", summary.suspicious_nodes]
    ];
    var html = '<div class="metric-grid">' + tiles.map(function (tile) {
      return '<div class="metric-tile"><span class="metric-value">' + esc(tile[1]) +
        '</span><span class="metric-label">' + esc(tile[0]) + "</span></div>";
    }).join("") + "</div>";

    if (betweenness === "skipped") {
      html += '<p class="search-help muted">Betweenness centrality was skipped: the graph is larger than the ' +
        "configured limit, so the O(V·E) computation is not run on request.</p>";
    }
    html += renderTopNodes(data.top_nodes, data);
    if (data.summary && data.summary.truncated) {
      html += '<p class="flash flash-warning" style="margin-top:12px">The graph hit the node/edge limit and was cut short — narrow the filters for a complete picture.</p>';
    }
    el.metrics.innerHTML = html;
  }

  function renderTopNodes(top, data) {
    if (!top) return "";
    var labels = { in_degree: "In-degree", out_degree: "Out-degree", pagerank: "PageRank", betweenness: "Betweenness" };
    var lookup = {};
    (data.nodes || []).forEach(function (node) { lookup[node.id] = node; });

    return Object.keys(labels).map(function (key) {
      var rows = top[key] || [];
      if (!rows.length) return "";
      return '<div class="top-block"><span class="field-label">Top ' + esc(labels[key]) + "</span><ul class=\"top-list\">" +
        rows.map(function (row) {
          var node = lookup[row.node] || {};
          return '<li><button type="button" class="link-btn mono" data-focus="' + esc(row.node) + '">' +
            esc(node.label || row.node) + '</button><span class="muted">' + esc(num(row.value, 4)) + "</span></li>";
        }).join("") + "</ul></div>";
    }).join("");
  }

  function renderNodeInspector(data, nodeId) {
    var node = (data.nodes || []).filter(function (item) { return item.id === nodeId; })[0];
    if (!node) return;
    var metrics = node.metrics ? '<div class="kv-grid">' +
      kv("In-degree", node.metrics.in_degree) + kv("Out-degree", node.metrics.out_degree) +
      kv("Weighted in", node.metrics.weighted_in_degree) + kv("Weighted out", node.metrics.weighted_out_degree) +
      kv("PageRank", num(node.metrics.pagerank, 6)) +
      kv("Betweenness", node.metrics.betweenness === null ? "skipped" : num(node.metrics.betweenness, 6)) +
      "</div>" : "";

    el.inspectorHint.textContent = node.kind;
    el.inspector.innerHTML =
      '<div class="badge-row">' + kindBadge(node) + labelBadge(node) + riskBadge(node) +
      (node.suspicious ? '<span class="badge badge-risk-high">flagged</span>' : "") + "</div>" +
      '<p class="mono strong">' + esc(node.full) + "</p>" +
      '<div class="kv-grid">' +
      kv("Type", esc(node.kind)) +
      kv("Source", esc(node.source || "—")) +
      kv("Time step", node.time_step === null || node.time_step === undefined ? "—" : esc(node.time_step)) +
      kv("Value", sats(node.value_sats)) +
      (node.kind === "address" ? kv("Tx count", esc(node.tx_count === null || node.tx_count === undefined ? "—" : node.tx_count)) : "") +
      (node.kind === "transaction" ? kv("In / out", esc((node.input_count || 0)) + " / " + esc((node.output_count || 0))) : "") +
      "</div>" + metrics;
  }

  function renderEdgeInspector(data, edgeId) {
    var edge = (data.edges || []).filter(function (item) { return item.id === edgeId; })[0];
    if (!edge) return;
    el.inspectorHint.textContent = "edge";
    el.inspector.innerHTML =
      '<div class="badge-row">' +
      (edge.estimated
        ? '<span class="badge badge-dataset">dataset edge</span>'
        : '<span class="badge badge-live">UTXO spend</span>') + "</div>" +
      '<p class="mono strong">' + esc(edge.source) + " → " + esc(edge.target) + "</p>" +
      '<div class="kv-grid">' +
      kv("Relationship", esc(edge.relationship || "—")) +
      kv("Value", edge.value_sats === null ? '<span class="muted">not published</span>' : sats(edge.value_sats)) +
      kv("Parallel spends", esc(edge.count)) +
      kv("Timestamp", edge.timestamp ? esc(String(edge.timestamp).replace("T", " ").slice(0, 19)) : "—") +
      "</div>" +
      (edge.estimated
        ? '<ul class="note-list"><li>Anonymised dataset edges record a structural link only; no satoshi amount is published.</li></ul>'
        : "");
  }

  function kv(label, content) {
    return '<div class="kv"><span class="kv-key">' + label + '</span><span class="kv-val">' + content + "</span></div>";
  }

  function kindBadge(node) {
    return '<span class="badge ' + (node.kind === "address" ? "badge-dataset" : "badge-live") + '">' + esc(node.kind) + "</span>";
  }

  function labelBadge(node) {
    if (!node.dataset_label || node.dataset_label === "unknown") {
      return '<span class="badge badge-unknown">no label</span>';
    }
    return '<span class="badge badge-label-' + esc(node.dataset_label) + '">' + esc(node.dataset_label) + "</span>";
  }

  function riskBadge(node) {
    if (!node.risk_category) return '<span class="badge badge-unknown">not assessed</span>';
    return '<span class="badge badge-risk-' + esc(node.risk_category) + '">' + esc(node.risk_category) + " risk</span>";
  }

  // ------------------------------------------------------------------ build
  function setBusy(busy) {
    el.busy.hidden = !busy;
    el.build.disabled = busy;
    if (busy) el.status.hidden = true;
  }

  function showError(message) {
    el.busy.hidden = true;
    el.status.hidden = false;
    el.status.innerHTML = '<div class="empty-state"><p class="flash flash-error" style="display:inline-block">' +
      esc(message) + "</p></div>";
  }

  async function buildGraph(overrides) {
    var params = collectParams(overrides);
    setBusy(true);
    try {
      var data = await window.ChainTrace.apiRequest("/api/graph/build", { method: "POST", body: params });
      renderGraph(data);
    } catch (err) {
      showError(err.message || "Could not build the graph.");
    } finally {
      setBusy(false);
    }
  }

  // ------------------------------------------------------------- selection
  function focusNode(nodeId) {
    if (!cy) return;
    var node = cy.getElementById(nodeId);
    if (!node || node.empty()) return;
    cy.nodes().removeClass("selected");
    node.addClass("selected");
    cy.animate({ center: { eles: node }, zoom: Math.max(cy.zoom(), 1.2) }, { duration: 250 });
    renderNodeInspector(currentGraph, nodeId);
  }

  function highlightSuspicious() {
    if (!cy) return;
    var flagged = cy.nodes().filter(function (node) { return node.data("suspicious") === 1; });
    if (!flagged.length) {
      el.inspectorHint.textContent = "no suspicious nodes";
      return;
    }
    cy.elements().removeClass("found");
    flagged.addClass("found");
    cy.animate({ fit: { eles: flagged, padding: 60 } }, { duration: 300 });
  }

  function searchInGraph(term) {
    if (!cy) return;
    cy.nodes().removeClass("found");
    if (!term) return;
    var needle = term.toLowerCase();
    var matches = cy.nodes().filter(function (node) {
      var data = node.data();
      return String(data.label).toLowerCase().indexOf(needle) >= 0 ||
        String(data.full).toLowerCase().indexOf(needle) >= 0;
    });
    if (matches.length) {
      matches.addClass("found");
      cy.animate({ fit: { eles: matches, padding: 70 } }, { duration: 250 });
    }
  }

  // ------------------------------------------------------------------ export
  function exportPng() {
    if (!cy || cy.elements().length === 0) { showError("Nothing to export — build a graph first."); return; }
    download("chaintrace-graph.png", cy.png({ full: true, scale: 2, bg: "#ffffff" }));
  }

  function exportSvg() {
    if (!cy || cy.elements().length === 0) { showError("Nothing to export — build a graph first."); return; }
    var svgNs = "http://www.w3.org/2000/svg";
    var nodes = cy.nodes();
    var box = nodes.boundingBox();
    var pad = 40;
    var width = Math.max(200, box.w + pad * 2);
    var height = Math.max(200, box.h + pad * 2);

    var svg = document.createElementNS(svgNs, "svg");
    svg.setAttribute("xmlns", svgNs);
    svg.setAttribute("width", width);
    svg.setAttribute("height", height);
    svg.setAttribute("viewBox", (box.x1 - pad) + " " + (box.y1 - pad) + " " + width + " " + height);

    var defs = document.createElementNS(svgNs, "defs");
    defs.innerHTML = '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#526a9c"/></marker>';
    svg.appendChild(defs);

    var background = document.createElementNS(svgNs, "rect");
    background.setAttribute("x", box.x1 - pad);
    background.setAttribute("y", box.y1 - pad);
    background.setAttribute("width", width);
    background.setAttribute("height", height);
    background.setAttribute("fill", "#ffffff");
    svg.appendChild(background);

    cy.edges().forEach(function (edge) {
      var line = document.createElementNS(svgNs, "line");
      var source = edge.source().renderedPosition();
      var target = edge.target().renderedPosition();
      line.setAttribute("x1", source.x); line.setAttribute("y1", source.y);
      line.setAttribute("x2", target.x); line.setAttribute("y2", target.y);
      line.setAttribute("stroke", edge.data("estimated") ? "#94a3b8" : "#526a9c");
      line.setAttribute("stroke-width", edge.data("estimated") ? 1 : 2);
      if (edge.data("estimated")) line.setAttribute("stroke-dasharray", "5 4");
      else line.setAttribute("marker-end", "url(#arrow)");
      svg.appendChild(line);
    });

    nodes.forEach(function (node) {
      var position = node.renderedPosition();
      var color = node.data("color");
      if (node.data("kind") === "address") {
        var rect = document.createElementNS(svgNs, "rect");
        rect.setAttribute("x", position.x - 13); rect.setAttribute("y", position.y - 13);
        rect.setAttribute("width", 26); rect.setAttribute("height", 26); rect.setAttribute("rx", 5);
        rect.setAttribute("fill", color); rect.setAttribute("stroke", node.data("border"));
        svg.appendChild(rect);
      } else {
        var circle = document.createElementNS(svgNs, "circle");
        circle.setAttribute("cx", position.x); circle.setAttribute("cy", position.y);
        circle.setAttribute("r", 15); circle.setAttribute("fill", color);
        circle.setAttribute("stroke", node.data("border"));
        svg.appendChild(circle);
      }
      var text = document.createElementNS(svgNs, "text");
      text.setAttribute("x", position.x); text.setAttribute("y", position.y + 26);
      text.setAttribute("fill", "#26324b"); text.setAttribute("font-size", "9");
      text.setAttribute("font-family", "Segoe UI, sans-serif"); text.setAttribute("text-anchor", "middle");
      text.textContent = node.data("label");
      svg.appendChild(text);
    });

    var markup = new XMLSerializer().serializeToString(svg);
    var url = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(markup);
    download("chaintrace-graph.svg", url);
  }

  // -------------------------------------------------------------- path finder
  async function findPath() {
    if (!currentGraph) { el.pathResult.innerHTML = '<p class="muted">Build a graph first.</p>'; return; }
    var source = el.pathFrom.value.trim();
    var target = el.pathTo.value.trim();
    if (!source || !target) { el.pathResult.innerHTML = '<p class="muted">Enter both node ids.</p>'; return; }
    el.pathResult.innerHTML = '<p class="muted">Searching…</p>';
    try {
      var path = await window.ChainTrace.apiRequest(
        "/api/graph/" + currentGraph.graph_id + "/shortest-path",
        { method: "POST", body: { source: source, target: target } }
      );
      renderPath(path);
    } catch (err) {
      el.pathResult.innerHTML = '<p class="flash flash-error">' + esc(err.message || "No path found.") + "</p>";
    }
  }

  function renderPath(path) {
    if (!cy) return;
    cy.edges().removeClass("path");
    cy.nodes().removeClass("found");
    var chain = "";
    for (var index = 0; index < path.nodes.length; index += 1) {
      var nodeId = path.nodes[index];
      var node = cy.getElementById(nodeId);
      if (node && !node.empty()) node.addClass("found");
      chain += '<span class="path-node mono">' + esc(nodeId) + "</span>";
      if (index < path.nodes.length - 1) chain += '<span class="path-arrow">→</span>';
    }
    (path.edges || []).forEach(function (edge) {
      var found = cy.edges().filter(function (item) {
        return item.data("source") === edge.source && item.data("target") === edge.target;
      });
      found.addClass("path");
    });
    el.pathResult.innerHTML = '<div class="path-chain">' + chain + "</div>" +
      '<p class="search-help muted">' + path.hops + " hop(s). Shortest path by number of hops between the returned sub-graph nodes.</p>";
    var pathNodes = cy.collection();
    path.nodes.forEach(function (id) { var n = cy.getElementById(id); if (n && !n.empty()) pathNodes = pathNodes.union(n); });
    if (pathNodes.length) cy.animate({ fit: { eles: pathNodes, padding: 70 } }, { duration: 300 });
  }

  // ------------------------------------------------------------------- wire
  el.form.addEventListener("submit", function (event) {
    event.preventDefault();
    buildGraph();
  });
  el.layout.addEventListener("change", function () { runLayout(); });
  el.find.addEventListener("input", function (event) { searchInGraph(event.target.value.trim()); });

  document.getElementById("g-zoom-in").addEventListener("click", function () { if (cy) cy.zoom({ level: cy.zoom() * 1.2, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }); });
  document.getElementById("g-zoom-out").addEventListener("click", function () { if (cy) cy.zoom({ level: cy.zoom() / 1.2, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }); });
  document.getElementById("g-fit").addEventListener("click", function () { if (cy) cy.fit(undefined, 40); });
  document.getElementById("g-suspicious").addEventListener("click", highlightSuspicious);
  document.getElementById("g-png").addEventListener("click", exportPng);
  document.getElementById("g-svg").addEventListener("click", exportSvg);
  el.pathRun.addEventListener("click", findPath);
  document.getElementById("g-expand").addEventListener("click", function () {
    if (!cy) return;
    var selected = cy.nodes(".selected");
    if (!selected.length) { el.inspectorHint.textContent = "select a node to expand"; return; }
    var node = currentGraph.nodes.filter(function (item) { return item.id === selected[0].id(); })[0];
    if (!node) return;
    buildGraph({ seed: node.full, depth: Math.min((parseInt(el.depth.value, 10) || 2) + 1, 5), direction: "both" });
  });

  document.addEventListener("click", function (event) {
    var target = event.target.closest("[data-focus]");
    if (target) focusNode(target.getAttribute("data-focus"));
  });

  // Seed the path finder and warn if there is no data yet.
  if (CONFIG.stats && !CONFIG.stats.available) {
    document.getElementById("g-hint").classList.add("muted");
  }
})();
