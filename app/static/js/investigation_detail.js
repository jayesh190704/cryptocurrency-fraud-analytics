/* ==========================================================================
   ChainTrace — Investigation Details workspace (PAGE 7)
   Renders one stored case: the selected transaction, connected addresses,
   related transactions, the saved graph snapshot, the latest model prediction,
   the structured risk factors, the notes and the case history — and wires the
   create/update/attach/note/trace actions.

   Honesty rules carried into the UI:
     * Every value comes from the server payload; unknown values show "—".
     * Predicted class / scores are labelled as model indicators, not verdicts.
     * The saved graph is rendered exactly as the tracing page produced it.
   ========================================================================== */
(function () {
  "use strict";

  var CONFIG = window.CHAINTRACE_INVESTIGATION || {};
  var cy = null;
  var data = null;

  var COLORS = { illicit: "#f43f5e", licit: "#22c55e", unknown: "#64719a" };
  var RISK_BORDER = { high: "#f43f5e", medium: "#f59e0b", low: "#22c55e" };

  var el = {
    title: document.getElementById("case-title"),
    status: document.getElementById("badge-status"),
    risk: document.getElementById("badge-risk"),
    facts: {
      investigator: document.getElementById("fact-investigator"),
      assignee: document.getElementById("fact-assignee"),
      created: document.getElementById("fact-created"),
      updated: document.getElementById("fact-updated"),
      txid: document.getElementById("fact-txid"),
      address: document.getElementById("fact-address"),
      score: document.getElementById("fact-score")
    },
    disclaimer: document.getElementById("disclaimer-text"),

    seedBody: document.getElementById("seed-body"),
    seedHint: document.getElementById("seed-hint"),
    addressRows: document.getElementById("address-rows"),
    addressEmpty: document.getElementById("address-empty"),
    addressHint: document.getElementById("address-hint"),
    relatedRows: document.getElementById("related-rows"),
    relatedEmpty: document.getElementById("related-empty"),
    relatedHint: document.getElementById("related-hint"),

    graphStatus: document.getElementById("graph-status"),
    traceDetail: document.getElementById("trace-detail"),
    traceTableWrap: document.getElementById("trace-table-wrap"),
    traceRows: document.getElementById("trace-rows"),

    predictionBody: document.getElementById("prediction-body"),
    predictionHint: document.getElementById("prediction-hint"),
    factorList: document.getElementById("factor-list"),
    factorEmpty: document.getElementById("factor-empty"),
    notesList: document.getElementById("notes-list"),
    notesEmpty: document.getElementById("notes-empty"),
    notesHint: document.getElementById("notes-hint"),

    historyList: document.getElementById("history-list"),
    historyEmpty: document.getElementById("history-empty"),

    updateForm: document.getElementById("update-form"),
    uStatus: document.getElementById("u-status"),
    uRisk: document.getElementById("u-risk"),
    uScore: document.getElementById("u-score"),
    uAssignee: document.getElementById("u-assignee"),
    uSubmit: document.getElementById("u-submit"),

    txForm: document.getElementById("tx-form"),
    txTxid: document.getElementById("tx-txid"),
    txRelation: document.getElementById("tx-relation"),
    txNote: document.getElementById("tx-note"),
    txSubmit: document.getElementById("tx-submit"),

    noteForm: document.getElementById("note-form"),
    nBody: document.getElementById("n-body"),
    nSubmit: document.getElementById("n-submit"),

    traceForm: document.getElementById("trace-form"),
    sTraceId: document.getElementById("s-traceid"),
    sSubmit: document.getElementById("s-submit")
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

  function kv(label, content) {
    return '<div class="kv"><span class="kv-key">' + esc(label) + '</span><span class="kv-val">' + content + "</span></div>";
  }

  function time(value) {
    return value ? esc(String(value).replace("T", " ").slice(0, 16)) : "—";
  }

  function pill(value, kind) {
    if (!value) return '<span class="badge badge-unknown">—</span>';
    return '<span class="pill pill-' + esc(kind || value) + '">' + esc(String(value).replace(/_/g, " ")) + "</span>";
  }

  // ------------------------------------------------------------------ load
  function load() {
    window.ChainTrace.apiRequest("/api/investigations/" + CONFIG.id)
      .then(render)
      .catch(function (err) {
        if (el.seedBody) {
          el.seedBody.innerHTML = '<div class="empty-state"><p class="flash flash-error" style="display:inline-block">' +
            esc(err.message || "Could not load the investigation.") + "</p></div>";
        }
      });
  }

  function render(payload) {
    data = payload;
    var inv = payload.investigation;
    renderHeader(inv);
    syncControls(inv);
    if (el.disclaimer) el.disclaimer.textContent = payload.disclaimer || "";
    renderSeed(payload.seed_transaction);
    renderAddresses(payload.connected_addresses || []);
    renderRelated(payload.related_transactions || []);
    renderGraph(payload.graph_snapshot);
    renderPrediction(payload.prediction);
    renderFactors(payload.risk_factors || []);
    renderNotes(inv.notes || []);
    renderHistory(payload.history || []);
  }

  function renderHeader(inv) {
    if (el.title) el.title.textContent = inv.title;
    if (el.status) {
      el.status.textContent = String(inv.status).replace(/_/g, " ");
      el.status.className = "pill pill-" + String(inv.status).replace(/_/g, "-");
    }
    if (el.risk) {
      el.risk.textContent = inv.risk_level + " risk";
      el.risk.className = "pill pill-" + inv.risk_level;
    }
    setText(el.facts.investigator, inv.investigator ? inv.investigator.name || "—" : "—");
    setText(el.facts.assignee, inv.assignee ? inv.assignee.name || "—" : "—");
    setText(el.facts.created, time(inv.created_at));
    setText(el.facts.updated, time(inv.updated_at));
    setText(el.facts.txid, inv.start_txid || "—");
    setText(el.facts.address, inv.start_address || "—");
    setText(el.facts.score, inv.risk_score === null || inv.risk_score === undefined ? "—" : inv.risk_score);
  }

  function setText(node, value) {
    if (node) node.textContent = value;
  }

  function syncControls(inv) {
    if (!el.updateForm) return;
    el.uStatus.value = inv.status;
    el.uRisk.value = inv.risk_level;
    el.uScore.value = inv.risk_score === null || inv.risk_score === undefined ? "" : inv.risk_score;
    el.uAssignee.value = inv.assigned_to === null || inv.assigned_to === undefined ? "" : String(inv.assigned_to);
  }

  // ------------------------------------------------------------ seed tx
  function renderSeed(seed) {
    if (!seed) {
      el.seedHint.textContent = "—";
      el.seedBody.innerHTML = '<div class="empty-state"><p>This case has no stored starting transaction.</p>' +
        '<p class="muted">Attach one below, or start the case from a transaction you have searched.</p></div>';
      return;
    }
    el.seedHint.textContent = seed.data_source + " · " + (seed.dataset ? seed.dataset.name : "no dataset");

    var label = seed.label
      ? '<span class="badge badge-label-' + esc(seed.label) + '">' + esc(seed.label) + "</span>"
      : '<span class="badge badge-unknown">no published label</span>';
    var risk = seed.risk_category
      ? '<span class="badge badge-risk-' + esc(seed.risk_category) + '">' + esc(seed.risk_category) + " risk</span>"
      : '<span class="badge badge-unknown">not assessed</span>';

    var html = '<div class="badge-row">' +
      '<span class="badge badge-' + (seed.data_source === "live" ? "live" : "dataset") + '">' + esc(seed.data_source) + "</span>" +
      label + risk + "</div>" +
      '<p class="mono strong" style="margin:10px 0 12px">' + esc(seed.txid) + "</p>" +
      '<div class="kv-grid">' +
      kv("Time step", seed.time_step === null || seed.time_step === undefined ? "—" : esc(seed.time_step)) +
      kv("Timestamp", time(seed.timestamp)) +
      kv("Inputs", esc(seed.input_count === null || seed.input_count === undefined ? "—" : seed.input_count)) +
      kv("Outputs", esc(seed.output_count === null || seed.output_count === undefined ? "—" : seed.output_count)) +
      kv("Total input (sat)", sats(seed.total_input_sats)) +
      kv("Total output (sat)", sats(seed.total_output_sats)) +
      kv("Fee (sat)", sats(seed.fee_sats)) +
      kv("Confirmed", seed.confirmed === null || seed.confirmed === undefined ? "—" : (seed.confirmed ? "yes" : "no")) +
      "</div>";

    var notes = seed.notes || [];
    if (notes.length) {
      html += '<ul class="note-list">' + notes.map(function (note) { return "<li>" + esc(note) + "</li>"; }).join("") + "</ul>";
    }
    el.seedBody.innerHTML = html;
  }

  // ------------------------------------------------------------ addresses
  function renderAddresses(items) {
    if (!items.length) {
      el.addressRows.innerHTML = "";
      el.addressEmpty.hidden = false;
      el.addressHint.textContent = "No address detail published";
      return;
    }
    el.addressEmpty.hidden = true;
    el.addressHint.textContent = items.length + " address(es)";
    el.addressRows.innerHTML = items.map(function (item) {
      return "<tr>" +
        '<td class="mono" title="' + esc(item.address) + '">' + esc(item.address) + "</td>" +
        "<td>" + esc((item.roles || []).join(", ")) + "</td>" +
        '<td class="num">' + esc(item.count) + "</td>" +
        '<td class="num">' + sats(item.value_sats) + "</td>" +
        "</tr>";
    }).join("");
  }

  // ------------------------------------------------------------ related
  function renderRelated(items) {
    if (!items.length) {
      el.relatedRows.innerHTML = "";
      el.relatedEmpty.hidden = false;
      return;
    }
    el.relatedEmpty.hidden = true;
    el.relatedHint.textContent = items.length + " related transaction(s)";
    el.relatedRows.innerHTML = items.map(function (item) {
      var label = item.label
        ? '<span class="badge badge-label-' + esc(item.label) + '">' + esc(item.label) + "</span>"
        : '<span class="badge badge-unknown">unknown</span>';
      return "<tr>" +
        '<td class="mono" title="' + esc(item.txid) + '">' + esc(item.txid.length > 24 ? item.txid.slice(0, 12) + "…" + item.txid.slice(-8) : item.txid) + "</td>" +
        "<td>" + esc((item.relationships || []).join(", ")) + "</td>" +
        "<td>" + esc(item.direction) + "</td>" +
        "<td>" + label + "</td>" +
        '<td class="num">' + esc(item.time_step === null || item.time_step === undefined ? "—" : item.time_step) + "</td>" +
        "</tr>";
    }).join("");
  }

  // ------------------------------------------------------------ graph
  function nodeColor(node) {
    return COLORS[node.dataset_label] || COLORS.unknown;
  }

  function buildElements(snapshot) {
    var nodes = (snapshot.nodes || []).map(function (node) {
      return {
        data: {
          id: node.id,
          label: node.label,
          full: node.full,
          kind: node.kind,
          hop: node.hop,
          color: nodeColor(node),
          border: RISK_BORDER[node.risk_category] || "rgba(100,116,139,0.55)",
          size: node.hop === 0 ? 38 : (node.kind === "address" ? 26 : 30),
          suspicious: node.suspicious ? 1 : 0,
          seed: node.hop === 0 ? 1 : 0
        }
      };
    });
    var edges = (snapshot.edges || []).map(function (edge) {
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
        "border-width": "data(seed) == 1 ? 3.5 : 1.2",
        width: "data(size)", height: "data(size)",
        label: "data(label)", "font-size": "9px", color: "#26324b",
        "text-valign": "bottom", "text-margin-y": 3,
        "text-outline-color": "#ffffff", "text-outline-width": 2
      }
    },
    { selector: 'node[kind = "address"]', style: { shape: "round-rectangle" } },
    { selector: 'node[kind = "transaction"]', style: { shape: "ellipse" } },
    { selector: "node.suspicious", style: { "border-color": "#facc15", "border-width": 3.5 } },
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
    return cy;
  }

  function runLayout() {
    if (!cy) return;
    var name = document.getElementById("g-layout").value;
    var options = { name: name, animate: false, padding: 30, fit: true };
    if (name === "breadthfirst") options.directed = true;
    if (name === "cose") { options.nodeOverlap = 6; options.idealEdgeLength = 70; }
    cy.layout(options).run();
  }

  function renderGraph(snapshot) {
    if (!snapshot || !(snapshot.nodes || []).length) {
      el.graphStatus.hidden = false;
      el.traceDetail.innerHTML = '<div class="empty-state"><p>No graph saved with this case.</p></div>';
      el.traceTableWrap.hidden = true;
      return;
    }
    el.graphStatus.hidden = true;
    ensureCy();
    cy.elements().remove();
    cy.add(buildElements(snapshot));
    cy.nodes().filter(function (n) { return n.data("suspicious") === 1; }).addClass("suspicious");
    runLayout();
    renderTraceDetail(snapshot);
  }

  function renderTraceDetail(snapshot) {
    var summary = snapshot.summary || {};
    var trace = snapshot.trace || {};
    var tiles = [
      ["Nodes", summary.node_count],
      ["Edges", summary.edge_count],
      ["Reachable", trace.reachable_nodes],
      ["Max hops", trace.max_hops],
      ["Suspicious", summary.suspicious_nodes]
    ];
    var html = '<div class="metric-grid">' + tiles.map(function (tile) {
      return '<div class="metric-box"><span class="metric-value">' + esc(tile[1] === undefined || tile[1] === null ? "—" : tile[1]) +
        '</span><span class="metric-label">' + esc(tile[0]) + "</span></div>";
    }).join("") + "</div>";

    var params = snapshot.params || {};
    html += '<div class="kv-grid" style="margin-top:12px">' +
      kv("Seed", esc(snapshot.seed || "—")) +
      kv("Graph type", esc(snapshot.graph_type || "—")) +
      kv("Direction", esc(params.direction || "—")) +
      kv("Max depth", esc(params.max_depth === undefined ? "—" : params.max_depth)) +
      "</div>";

    var paths = snapshot.paths || [];
    if (paths.length) {
      html += '<div class="top-block"><span class="field-label">Suspicious chains</span>' +
        paths.map(function (path) {
          var chain = (path.nodes || []).map(function (id) { return '<span class="path-node mono">' + esc(id) + "</span>"; }).join('<span class="path-arrow">→</span>');
          return '<div class="path-block"><div class="path-chain">' + chain + "</div>" +
            '<p class="search-help muted">' + esc(path.hops) + " hop(s) · " +
            (path.value_sats === null ? "value not published" : sats(path.value_sats) + " sat") + "</p></div>";
        }).join("") + "</div>";
    }

    var notes = snapshot.notes || [];
    if (notes.length) {
      html += '<ul class="note-list">' + notes.map(function (n) { return "<li>" + esc(n) + "</li>"; }).join("") + "</ul>";
    }
    el.traceDetail.innerHTML = html;

    var rows = snapshot.path_table || [];
    if (rows.length) {
      el.traceTableWrap.hidden = false;
      el.traceRows.innerHTML = rows.map(function (row) {
        var rel = row.estimated
          ? '<span class="badge badge-dataset">dataset edge</span>'
          : '<span class="badge badge-live">UTXO spend</span>';
        return "<tr>" +
          '<td class="num">' + esc(row.to_hop === null || row.to_hop === undefined ? "—" : row.to_hop) + "</td>" +
          '<td class="mono" title="' + esc(row.from) + '">' + esc(row.from_label) + "</td>" +
          '<td class="mono" title="' + esc(row.to) + '">' + esc(row.to_label) + "</td>" +
          "<td>" + rel + "</td>" +
          '<td class="num">' + sats(row.value_sats) + "</td>" +
          '<td class="num">' + esc(row.count) + "</td>" +
          "</tr>";
      }).join("");
    } else {
      el.traceTableWrap.hidden = true;
    }
  }

  // ------------------------------------------------------------ prediction
  function renderPrediction(prediction) {
    if (!prediction) {
      el.predictionHint.textContent = "None stored";
      el.predictionBody.innerHTML = '<div class="empty-state"><p>No prediction has been stored for this transaction.</p>' +
        '<p class="muted">Run it on the Fraud Detection page; results appear here automatically.</p></div>';
      return;
    }
    el.predictionHint.textContent = prediction.model_name + " " + prediction.model_version;

    var category = prediction.risk_category || "unknown";
    var meterClass = category === "high" ? "is-high" : (category === "medium" ? "is-medium" : "is-low");
    var score = prediction.risk_score === null || prediction.risk_score === undefined ? 0 : prediction.risk_score;

    var html = '<div class="result-head" style="margin-bottom:12px">' +
      '<div class="result-title">' +
      pill(prediction.predicted_class, prediction.predicted_class === "illicit" ? "illicit" : "licit") +
      pill(category + " risk", category) +
      '<span class="badge badge-unknown">' + esc(prediction.prediction_source || "combined") + "</span>" +
      "</div>" +
      '<span class="muted">' + time(prediction.created_at) + "</span></div>" +
      '<div class="metric-grid">' +
      metricBox("Model probability", fmt(prediction.probability), "P(illicit) from the classifier") +
      metricBox("Model score", fmt(prediction.model_score), "probability × 100") +
      metricBox("Rule score", fmt(prediction.rule_score), "transparent stored facts") +
      metricBox("Final assessment", fmt(prediction.risk_score), "configurable blend") +
      "</div>" +
      '<div class="risk-meter"><div class="risk-meter-fill ' + meterClass + '" style="width:' + Math.max(0, Math.min(100, score)) + '%"></div></div>';

    var rules = prediction.risk_rules || [];
    if (rules.length) {
      html += '<div class="top-block"><span class="field-label">Rule contributions</span><ul class="top-list">' +
        rules.map(function (rule) {
          return "<li><span>" + esc(rule.rule || rule.detail || "rule") + '</span><span class="muted">+' +
            esc(rule.weight === undefined ? "" : rule.weight) + "</span></li>";
        }).join("") + "</ul></div>";
    }

    var features = (prediction.contributing_features || []).slice(0, 10);
    if (features.length) {
      html += '<div class="top-block"><span class="field-label">Top contributing features</span>' +
        '<div class="contrib-list">' + features.map(function (feature) {
          var magnitude = Math.min(100, Math.abs(Number(feature.contribution) || 0) * 100);
          var direction = feature.direction === "down" ? "down" : "up";
          return '<div class="contrib-row">' +
            '<span class="contrib-name">' + esc(feature.feature) +
            (feature.group ? ' <span class="contrib-group">' + esc(feature.group) + "</span>" : "") + "</span>" +
            '<span class="contrib-track"><span class="contrib-fill ' + direction + '" style="width:' + magnitude + '%"></span></span>' +
            '<span class="contrib-value">' + esc(Number(feature.contribution || 0).toFixed(3)) + "</span>" +
            "</div>";
        }).join("") + "</div></div>";
    }

    html += '<p class="search-help muted" style="margin-top:12px">A prediction is a statistical indicator, not proof of criminal conduct.</p>';
    el.predictionBody.innerHTML = html;
  }

  function metricBox(label, value, foot) {
    return '<div class="metric-box"><span class="metric-value">' + esc(value) +
      '</span><span class="metric-label">' + esc(label) + "</span>" +
      (foot ? '<span class="metric-foot">' + esc(foot) + "</span>" : "") + "</div>";
  }

  function fmt(value) {
    if (value === null || value === undefined) return "—";
    return Number(value).toFixed(2);
  }

  // ------------------------------------------------------------ factors
  function renderFactors(factors) {
    if (!factors.length) {
      el.factorList.innerHTML = "";
      el.factorEmpty.hidden = false;
      return;
    }
    el.factorEmpty.hidden = true;
    el.factorList.innerHTML = factors.map(function (factor) {
      var detail = factor.detail ? ' <span class="muted">' + esc(factor.detail) + "</span>" : "";
      return "<li><strong>" + esc(factor.label) + "</strong> " +
        '<span class="badge badge-unknown">' + esc(factor.source) + "</span>" + detail + "</li>";
    }).join("");
  }

  // ------------------------------------------------------------ notes
  function renderNotes(notes) {
    el.notesHint.textContent = notes.length + " note(s)";
    if (!notes.length) {
      el.notesList.innerHTML = "";
      el.notesEmpty.hidden = false;
      return;
    }
    el.notesEmpty.hidden = true;
    el.notesList.innerHTML = notes.map(function (note) {
      return '<li class="note-item"><span class="history-meta">' + time(note.created_at) + " · " +
        esc(note.author || "unknown") + "</span><br>" + esc(note.body) + "</li>";
    }).join("");
  }

  // ------------------------------------------------------------ history
  function renderHistory(items) {
    if (!items.length) {
      el.historyList.innerHTML = "";
      el.historyEmpty.hidden = false;
      return;
    }
    el.historyEmpty.hidden = true;
    el.historyList.innerHTML = items.map(function (item) {
      return "<li><div class=\"history-item\" style=\"cursor:default\">" +
        '<span class="history-seed">' + esc(String(item.action).replace(/\./g, " · ")) + "</span>" +
        '<span class="history-meta">' + time(item.created_at) + " · " +
        esc(item.actor ? (item.actor.name || "unknown") : "system") + "</span>" +
        (item.details ? '<span class="history-meta">' + esc(item.details) + "</span>" : "") +
        "</div></li>";
    }).join("");
  }

  // ------------------------------------------------------------ actions
  function busy(button, isBusy, label) {
    if (!button) return;
    button.disabled = isBusy;
    if (label) {
      if (isBusy) {
        button.dataset.label = button.textContent;
        button.textContent = label;
      } else if (button.dataset.label) {
        button.textContent = button.dataset.label;
      }
    }
  }

  function alertError(message) {
    var content = document.querySelector(".content");
    if (!content) return;
    var existing = document.getElementById("investigation-action-alert");
    if (existing) existing.remove();
    var notice = document.createElement("div");
    notice.id = "investigation-action-alert";
    notice.className = "flash flash-error";
    notice.setAttribute("role", "alert");
    var text = document.createElement("span");
    text.textContent = message || "The action could not be completed.";
    var close = document.createElement("button");
    close.type = "button";
    close.className = "flash-close";
    close.setAttribute("aria-label", "Dismiss");
    close.textContent = "\u00d7";
    close.addEventListener("click", function () { notice.remove(); });
    notice.appendChild(text);
    notice.appendChild(close);
    content.prepend(notice);
    notice.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  function submitUpdate(event) {
    event.preventDefault();
    var payload = {
      status: el.uStatus.value,
      risk_level: el.uRisk.value,
      assigned_to: el.uAssignee.value ? parseInt(el.uAssignee.value, 10) : null
    };
    payload.risk_score = el.uScore.value === "" ? null : parseFloat(el.uScore.value);
    busy(el.uSubmit, true, "Saving…");
    window.ChainTrace.apiRequest("/api/investigations/" + CONFIG.id, { method: "PUT", body: payload })
      .then(function () { load(); })
      .catch(function (err) { alertError(err.message); })
      .finally(function () { busy(el.uSubmit, false); });
  }

  function submitTransaction(event) {
    event.preventDefault();
    var payload = { txid: el.txTxid.value.trim(), relation: el.txRelation.value };
    if (el.txNote.value.trim()) payload.note = el.txNote.value.trim();
    if (!payload.txid) { alertError("Enter a transaction id."); return; }
    busy(el.txSubmit, true, "Adding…");
    window.ChainTrace.apiRequest("/api/investigations/" + CONFIG.id + "/transactions", { method: "POST", body: payload })
      .then(function () { el.txForm.reset(); load(); })
      .catch(function (err) { alertError(err.message); })
      .finally(function () { busy(el.txSubmit, false); });
  }

  function submitNote(event) {
    event.preventDefault();
    var body = el.nBody.value.trim();
    if (!body) { alertError("Enter a note."); return; }
    busy(el.nSubmit, true, "Saving…");
    window.ChainTrace.apiRequest("/api/investigations/" + CONFIG.id + "/notes", { method: "POST", body: { body: body } })
      .then(function () { el.noteForm.reset(); load(); })
      .catch(function (err) { alertError(err.message); })
      .finally(function () { busy(el.nSubmit, false); });
  }

  function submitTrace(event) {
    event.preventDefault();
    var traceId = el.sTraceId.value.trim();
    if (!traceId) { alertError("Enter a trace id."); return; }
    busy(el.sSubmit, true, "Saving…");
    window.ChainTrace.apiRequest("/api/investigations/" + CONFIG.id + "/trace", { method: "POST", body: { trace_id: traceId } })
      .then(function () { el.traceForm.reset(); load(); })
      .catch(function (err) { alertError(err.message); })
      .finally(function () { busy(el.sSubmit, false); });
  }

  // ------------------------------------------------------------------ wire
  if (el.updateForm) el.updateForm.addEventListener("submit", submitUpdate);
  if (el.txForm) el.txForm.addEventListener("submit", submitTransaction);
  if (el.noteForm) el.noteForm.addEventListener("submit", submitNote);
  if (el.traceForm) el.traceForm.addEventListener("submit", submitTrace);

  var layoutSelect = document.getElementById("g-layout");
  if (layoutSelect) layoutSelect.addEventListener("change", runLayout);
  bind("g-zoom-in", function () { if (cy) cy.zoom({ level: cy.zoom() * 1.2, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }); });
  bind("g-zoom-out", function () { if (cy) cy.zoom({ level: cy.zoom() / 1.2, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } }); });
  bind("g-fit", function () { if (cy) cy.fit(undefined, 40); });

  function bind(id, handler) {
    var node = document.getElementById(id);
    if (node) node.addEventListener("click", handler);
  }

  if (el.updateForm) load();
})();
