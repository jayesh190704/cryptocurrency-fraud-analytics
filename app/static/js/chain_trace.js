/* ==========================================================================
   ChainTrace — Fraud Chain Tracing page
   Runs a server-side multi-hop trace, renders the chain with Cytoscape.js and
   fills the structured path table, the suspicious-chain list and the trace
   history.

   Honesty rules carried into the UI:
     * A dashed edge is a dataset edge (no satoshi value published).
     * Node colour reflects the *stored* dataset label; risk rings reflect a
       *stored* risk assessment.  Nothing is inferred here.
     * The server's interpretation notes are shown verbatim.
   ========================================================================== */
(function () {
  "use strict";

  var CONFIG = window.CHAINTRACE_TRACE || {};
  var cy = null;
  var current = null;

  var COLORS = { illicit: "#f43f5e", licit: "#22c55e", unknown: "#64719a" };
  var RISK_BORDER = { high: "#f43f5e", medium: "#f59e0b", low: "#22c55e" };

  var el = {
    form: document.getElementById("trace-form"),
    type: document.getElementById("t-type"),
    seed: document.getElementById("t-seed"),
    depth: document.getElementById("t-depth"),
    direction: document.getElementById("t-direction"),
    dataset: document.getElementById("t-dataset"),
    source: document.getElementById("t-source"),
    minValue: document.getElementById("t-minvalue"),
    risk: document.getElementById("t-risk"),
    tsMin: document.getElementById("t-tsmin"),
    tsMax: document.getElementById("t-tsmax"),
    maxPaths: document.getElementById("t-maxpaths"),
    maxNodes: document.getElementById("t-maxnodes"),
    run: document.getElementById("t-run"),

    title: document.getElementById("trace-title"),
    layout: document.getElementById("t-layout"),
    status: document.getElementById("trace-status"),
    busy: document.getElementById("trace-busy"),
    summary: document.getElementById("trace-summary"),
    summaryHint: document.getElementById("summary-hint"),
    paths: document.getElementById("suspect-paths"),
    notes: document.getElementById("trace-notes"),
    rows: document.getElementById("path-rows"),
    tableEmpty: document.getElementById("path-table-empty"),
    tableHint: document.getElementById("path-table-hint"),
    history: document.getElementById("trace-history"),
    historyEmpty: document.getElementById("history-empty")
  };

  // ------------------------------------------------------------------ utils
  function esc(value) {
    return String(value === null || value === undefined ? "" : value).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function sats(value) {
    if (value === null || value === undefined) return "—";
    return Number(value).toLocaleString();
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
    var params = {
      graph_type: el.type.value,
      seed: el.seed.value.trim(),
      max_depth: parseInt(el.depth.value, 10) || 3,
      direction: el.direction.value,
      max_paths: parseInt(el.maxPaths.value, 10) || 10,
      max_nodes: parseInt(el.maxNodes.value, 10) || 150
    };
    if (el.dataset.value) params.dataset_id = parseInt(el.dataset.value, 10);
    if (el.source.value.trim()) params.source = el.source.value.trim();
    if (el.minValue.value !== "") params.min_value_sats = parseInt(el.minValue.value, 10);
    if (el.risk.value) params.risk_threshold = el.risk.value;
    if (el.tsMin.value !== "") params.time_step_min = parseInt(el.tsMin.value, 10);
    if (el.tsMax.value !== "") params.time_step_max = parseInt(el.tsMax.value, 10);
    return Object.assign(params, overrides || {});
  }

  // -------------------------------------------------------------- rendering
  function nodeColor(node) {
    return COLORS[node.dataset_label] || COLORS.unknown;
  }

  function buildElements(data) {
    var nodes = (data.nodes || []).map(function (node) {
      return {
        data: {
          id: node.id,
          label: node.label,
          full: node.full,
          kind: node.kind,
          hop: node.hop,
          color: nodeColor(node),
          border: RISK_BORDER[node.risk_category] || "rgba(100,116,139,0.55)",
          borderWidth: node.risk_category ? 2.5 : 1.2,
          size: node.hop === 0 ? 38 : (node.kind === "address" ? 26 : 30),
          suspicious: node.suspicious ? 1 : 0,
          seed: node.hop === 0 ? 1 : 0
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
          width: edge.value_sats ? Math.min(6, 1 + Math.log10(edge.value_sats + 1)) : 1.2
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
        width: "data(size)", height: "data(size)",
        label: "data(label)", "font-size": "9px", color: "#26324b",
        "text-valign": "bottom", "text-margin-y": 3,
        "text-outline-color": "#ffffff", "text-outline-width": 2
      }
    },
    { selector: 'node[kind = "address"]', style: { shape: "round-rectangle" } },
    { selector: 'node[kind = "transaction"]', style: { shape: "ellipse" } },
    { selector: "node[seed = 1]", style: { "border-color": "#22d3ee", "border-width": 3.5 } },
    { selector: "node.suspicious", style: { "border-color": "#facc15", "border-width": 3.5 } },
    { selector: "node.selected", style: { "border-color": "#7c3aed", "border-width": 4 } },
    {
      selector: "edge",
      style: {
        "curve-style": "bezier",
        "line-color": "data(lineColor)",
        "line-style": "data(lineStyle)",
        width: "data(width)",
        "target-arrow-color": "data(lineColor)",
        "target-arrow-shape": "triangle",
        "arrow-scale": 0.8
      }
    },
    { selector: "edge.path", style: { "line-color": "#22d3ee", "target-arrow-color": "#22d3ee", width: 3.5, "z-index": 5 } }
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
      renderNodeInspector(node.id());
    });
    cy.on("tap", function (event) {
      if (event.target === cy) cy.nodes().removeClass("selected");
    });
    return cy;
  }

  function runLayout() {
    if (!cy) return;
    var options = { name: el.layout.value, animate: false, padding: 30, fit: true };
    if (options.name === "breadthfirst") options.directed = true;
    if (options.name === "cose") { options.nodeOverlap = 6; options.idealEdgeLength = 70; }
    cy.layout(options).run();
  }

  function renderTrace(data) {
    ensureCy();
    cy.elements().remove();
    cy.add(buildElements(data));
    cy.nodes().filter(function (node) { return node.data("suspicious") === 1; }).addClass("suspicious");
    current = data;

    el.title.textContent = "Traced chain · " + data.summary.node_count + " nodes / " + data.summary.edge_count + " edges";
    el.status.hidden = true;
    el.summaryHint.textContent = data.summary.truncated ? "truncated" : "complete";
    runLayout();
    renderSummary(data);
    renderPaths(data);
    renderNotes(data);
    renderTable(data);
  }

  function renderSummary(data) {
    var trace = data.trace || {};
    var tiles = [
      ["Reachable", trace.reachable_nodes],
      ["Max hops", trace.max_hops],
      ["Depth", trace.depth_reached + " / " + (data.params && data.params.max_depth)],
      ["Nodes", data.summary.node_count],
      ["Edges", data.summary.edge_count],
      ["Observed", trace.observed_edges],
      ["Estimated", trace.estimated_edges],
      ["Suspicious", data.summary.suspicious_nodes]
    ];
    var html = '<div class="metric-grid">' + tiles.map(function (tile) {
      return '<div class="metric-tile"><span class="metric-value">' + esc(tile[1]) +
        '</span><span class="metric-label">' + esc(tile[0]) + "</span></div>";
    }).join("") + "</div>";

    var histogram = trace.hop_histogram || {};
    var hopKeys = Object.keys(histogram);
    if (hopKeys.length) {
      html += '<div class="top-block"><span class="field-label">Nodes per hop</span><ul class="top-list">' +
        hopKeys.map(function (hop) {
          return '<li><span>Hop ' + esc(hop) + '</span><span class="muted">' + esc(histogram[hop]) + "</span></li>";
        }).join("") + "</ul></div>";
    }
    if (trace.cycle_detected) {
      html += '<p class="search-help muted">A cycle was encountered; each node is followed once.</p>';
    }
    if (data.summary.truncated) {
      html += '<p class="flash flash-warning" style="margin-top:12px">The trace hit the node limit and was cut short — reduce the depth or narrow the filters.</p>';
    }
    el.summary.innerHTML = html;
    renderHopChart(data);
  }

  function renderHopChart(data) {
    var host = document.getElementById("trace-hop-chart");
    var charts = window.ChainTraceCharts;
    if (!host || !charts) return;

    var counts = {};
    (data.nodes || []).forEach(function (node) {
      var hop = Number(node.hop);
      if (Number.isInteger(hop) && hop >= 0) {
        counts[hop] = (counts[hop] || 0) + 1;
      }
    });
    var hops = Object.keys(counts).map(Number).sort(function (a, b) { return a - b; });
    if (!hops.length) {
      charts.emptyNote(host, "No reachable nodes were returned for this trace.");
      return;
    }

    charts.bars(host, {
      labels: hops.map(function (hop) { return hop === 0 ? "Seed" : "Hop " + hop; }),
      values: hops.map(function (hop) { return counts[hop]; }),
      valueFormat: function (value) { return String(Math.round(value)); },
      colorFor: function (label, index) {
        return index === 0 ? charts.PALETTE.cyan : charts.PALETTE.purple;
      }
    });
  }

  function renderPaths(data) {
    var paths = data.paths || [];
    if (!paths.length) {
      el.paths.innerHTML = '<div class="empty-state"><p>No chain connects two nodes already flagged by stored evidence in this trace.</p>' +
        '<p class="muted">That is not evidence of innocence — only that no qualifying stored link was found.</p></div>';
      return;
    }
    el.paths.innerHTML = paths.map(function (path, index) {
      var chain = path.nodes.map(function (id) {
        return '<span class="path-node mono">' + esc(id) + "</span>";
      }).join('<span class="path-arrow">→</span>');
      var value = path.value_sats === null ? "value not published" : sats(path.value_sats) + " sat";
      return '<div class="path-block">' +
        '<div class="path-chain">' + chain + "</div>" +
        '<p class="search-help muted">' + path.hops + " hop(s) · " + esc(value) +
        (path.estimated ? " · includes estimated dataset edge(s)" : " · observed UTXO") + "</p>" +
        '<button type="button" class="link-btn" data-trace-path="' + index + '">Show in graph</button>' +
        "</div>";
    }).join("");
  }

  function renderNotes(data) {
    var notes = (data.notes || []).slice();
    if (data.disclaimer) notes.push(data.disclaimer);
    el.notes.innerHTML = notes.map(function (note) { return "<li>" + esc(note) + "</li>"; }).join("");
  }

  function renderTable(data) {
    var rows = data.path_table || [];
    if (!rows.length) {
      el.rows.innerHTML = "";
      el.tableEmpty.hidden = false;
      el.tableHint.textContent = "One row per traced edge";
      return;
    }
    el.tableEmpty.hidden = true;
    el.tableHint.textContent = rows.length + " traced edge(s)";
    el.rows.innerHTML = rows.map(function (row) {
      var rel = row.estimated
        ? '<span class="badge badge-dataset">dataset edge</span>'
        : '<span class="badge badge-live">UTXO spend</span>';
      var timestamp = row.timestamp ? esc(String(row.timestamp).replace("T", " ").slice(0, 19)) : "—";
      return "<tr>" +
        '<td class="num">' + esc(row.to_hop === null ? "—" : row.to_hop) + "</td>" +
        '<td class="mono" title="' + esc(row.from) + '">' + esc(row.from_label) + "</td>" +
        '<td class="mono" title="' + esc(row.to) + '">' + esc(row.to_label) + "</td>" +
        "<td>" + rel + "</td>" +
        '<td class="num">' + sats(row.value_sats) + "</td>" +
        '<td class="num">' + esc(row.count) + "</td>" +
        "<td>" + timestamp + "</td>" +
        "</tr>";
    }).join("");
  }

  function renderNodeInspector(nodeId) {
    if (!current) return;
    var node = (current.nodes || []).filter(function (item) { return item.id === nodeId; })[0];
    if (!node) return;
    var label = node.dataset_label && node.dataset_label !== "unknown"
      ? '<span class="badge badge-label-' + esc(node.dataset_label) + '">' + esc(node.dataset_label) + "</span>"
      : '<span class="badge badge-unknown">no label</span>';
    var risk = node.risk_category
      ? '<span class="badge badge-risk-' + esc(node.risk_category) + '">' + esc(node.risk_category) + " risk</span>"
      : '<span class="badge badge-unknown">not assessed</span>';
    var hop = node.hop === null || node.hop === undefined ? "—" : node.hop;

    el.summary.innerHTML =
      '<div class="badge-row">' +
      '<span class="badge badge-dataset">' + esc(node.kind) + "</span>" + label + risk +
      (node.suspicious ? '<span class="badge badge-risk-high">flagged</span>' : "") +
      "</div>" +
      '<p class="mono strong">' + esc(node.full) + "</p>" +
      '<div class="kv-grid">' +
      kv("Hop distance", hop) +
      kv("Source", esc(node.source || "—")) +
      kv("Time step", node.time_step === null || node.time_step === undefined ? "—" : esc(node.time_step)) +
      kv("Value", sats(node.value_sats)) +
      "</div>";
    el.summaryHint.textContent = node.kind;
  }

  function kv(label, content) {
    return '<div class="kv"><span class="kv-key">' + label + '</span><span class="kv-val">' + content + "</span></div>";
  }

  // ------------------------------------------------------------------ export
  function exportPng() {
    if (!cy || cy.elements().length === 0) { showError("Nothing to export — run a trace first."); return; }
    download("chaintrace-trace.png", cy.png({ full: true, scale: 2, bg: "#ffffff" }));
  }

  function exportSvg() {
    if (!cy || cy.elements().length === 0) { showError("Nothing to export — run a trace first."); return; }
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

    cy.edges().forEach(function (edge) {
      var line = document.createElementNS(svgNs, "line");
      var source = edge.source().renderedPosition();
      var target = edge.target().renderedPosition();
      line.setAttribute("x1", source.x); line.setAttribute("y1", source.y);
      line.setAttribute("x2", target.x); line.setAttribute("y2", target.y);
      line.setAttribute("stroke", edge.data("estimated") ? "#94a3b8" : "#526a9c");
      line.setAttribute("stroke-width", edge.data("estimated") ? 1 : 2);
      if (edge.data("estimated")) line.setAttribute("stroke-dasharray", "5 4");
      svg.appendChild(line);
    });

    nodes.forEach(function (node) {
      var position = node.renderedPosition();
      var shape;
      if (node.data("kind") === "address") {
        shape = document.createElementNS(svgNs, "rect");
        shape.setAttribute("x", position.x - 13); shape.setAttribute("y", position.y - 13);
        shape.setAttribute("width", 26); shape.setAttribute("height", 26); shape.setAttribute("rx", 5);
      } else {
        shape = document.createElementNS(svgNs, "circle");
        shape.setAttribute("cx", position.x); shape.setAttribute("cy", position.y); shape.setAttribute("r", 15);
      }
      shape.setAttribute("fill", node.data("color"));
      shape.setAttribute("stroke", node.data("border"));
      svg.appendChild(shape);

      var text = document.createElementNS(svgNs, "text");
      text.setAttribute("x", position.x); text.setAttribute("y", position.y + 26);
      text.setAttribute("fill", "#26324b"); text.setAttribute("font-size", "9");
      text.setAttribute("text-anchor", "middle");
      text.textContent = node.data("label");
      svg.appendChild(text);
    });

    var markup = new XMLSerializer().serializeToString(svg);
    download("chaintrace-trace.svg", "data:image/svg+xml;charset=utf-8," + encodeURIComponent(markup));
  }

  function focusNode(nodeId) {
    if (!cy) return;
    var node = cy.getElementById(nodeId);
    if (!node || node.empty()) return;
    cy.nodes().removeClass("selected");
    node.addClass("selected");
    cy.animate({ center: { eles: node }, zoom: Math.max(cy.zoom(), 1.2) }, { duration: 250 });
    renderNodeInspector(nodeId);
  }

  function highlightSuspicious() {
    if (!cy) return;
    var flagged = cy.nodes().filter(function (node) { return node.data("suspicious") === 1; });
    if (!flagged.length) { el.summaryHint.textContent = "no suspicious nodes"; return; }
    flagged.addClass("found");
    cy.animate({ fit: { eles: flagged, padding: 60 } }, { duration: 300 });
  }

  // ------------------------------------------------------------------- run
  function setBusy(busy) {
    el.busy.hidden = !busy;
    el.run.disabled = busy;
    if (busy) el.status.hidden = true;
  }

  function showError(message) {
    el.busy.hidden = true;
    el.status.hidden = false;
    el.status.innerHTML = '<div class="empty-state"><p class="flash flash-error" style="display:inline-block">' +
      esc(message) + "</p></div>";
  }

  async function runTrace(params) {
    if (!params || Object.keys(params).length === 0) {
      params = collectParams();
    }
    if (!params.seed) { showError("Enter a starting transaction id or address."); return; }
    setBusy(true);
    try {
      var data = await window.ChainTrace.apiRequest("/api/trace/run", { method: "POST", body: params });
      renderTrace(data);
      prependHistory(data);
    } catch (err) {
      showError(err.message || "Could not run the trace.");
    } finally {
      setBusy(false);
    }
  }

  function loadTrace(traceId) {
    window.ChainTrace.apiRequest("/api/trace/" + traceId)
      .then(renderTrace)
      .catch(function (err) { showError(err.message || "Could not load that trace."); });
  }

  // --------------------------------------------------------------- history
  function historyItem(summary) {
    return '<li><button type="button" class="history-item" data-trace="' + esc(summary.trace_id) + '">' +
      '<span class="history-seed mono">' + esc(summary.seed) + "</span>" +
      '<span class="history-meta">' + esc(summary.direction) + " · depth " + esc(summary.max_depth) +
      " · " + esc(summary.node_count) + " nodes · " + esc(summary.edge_count) + " edges</span>" +
      "</button></li>";
  }

  function prependHistory(data) {
    if (!data || !data.trace_id) return;
    el.historyEmpty.hidden = true;
    var summary = {
      trace_id: data.trace_id,
      seed: (data.params && data.params.seed) || "",
      direction: (data.params && data.params.direction) || "",
      max_depth: (data.params && data.params.max_depth) || "",
      node_count: data.summary.node_count,
      edge_count: data.summary.edge_count
    };
    var existing = el.history.querySelector('[data-trace="' + data.trace_id + '"]');
    if (existing) return;
    el.history.insertAdjacentHTML("afterbegin", historyItem(summary));
  }

  function refreshHistory() {
    window.ChainTrace.apiRequest("/api/trace/history")
      .then(function (items) {
        if (!items.length) { el.history.innerHTML = ""; el.historyEmpty.hidden = false; return; }
        el.historyEmpty.hidden = true;
        el.history.innerHTML = items.map(historyItem).join("");
      })
      .catch(function () { /* history is a convenience; ignore transient errors */ });
  }

  // ------------------------------------------------------------------- wire
  el.form.addEventListener("submit", function (event) {
    event.preventDefault();
    runTrace();
  });
  el.layout.addEventListener("change", runLayout);

  document.getElementById("t-zoom-in").addEventListener("click", function () { if (cy) cy.zoom({ level: cy.zoom() * 1.2, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }); });
  document.getElementById("t-zoom-out").addEventListener("click", function () { if (cy) cy.zoom({ level: cy.zoom() / 1.2, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }); });
  document.getElementById("t-fit").addEventListener("click", function () { if (cy) cy.fit(undefined, 40); });
  document.getElementById("t-suspicious").addEventListener("click", highlightSuspicious);
  document.getElementById("t-png").addEventListener("click", exportPng);
  document.getElementById("t-svg").addEventListener("click", exportSvg);
  document.getElementById("history-refresh").addEventListener("click", refreshHistory);

  document.addEventListener("click", function (event) {
    var historyButton = event.target.closest("[data-trace]");
    if (historyButton) { loadTrace(historyButton.getAttribute("data-trace")); return; }

    var pathButton = event.target.closest("[data-trace-path]");
    if (pathButton && current) {
      var path = (current.paths || [])[parseInt(pathButton.getAttribute("data-trace-path"), 10)];
      if (path && cy) {
        cy.edges().removeClass("path");
        (path.rows || []).forEach(function (row) {
          cy.edges().filter(function (item) {
            return item.data("source") === row.from && item.data("target") === row.to;
          }).addClass("path");
        });
        var collection = cy.collection();
        path.nodes.forEach(function (id) {
          var node = cy.getElementById(id);
          if (node && !node.empty()) collection = collection.union(node);
        });
        if (collection.length) cy.animate({ fit: { eles: collection, padding: 70 } }, { duration: 300 });
      }
    }
  });
})();
