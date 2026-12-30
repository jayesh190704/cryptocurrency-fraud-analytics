/* ==========================================================================
   ChainTrace — Fraud Detection page (PAGE 6)
   Calls POST /api/fraud/predict and renders the returned breakdown.  The three
   risk quantities are always shown separately:
     * model probability  (the classifier output)
     * rule score         (transparent, stored-fact rules)
     * final assessment   (the configurable weighted blend)
   Nothing here invents a number; every value comes from the API response.
   ========================================================================== */
(function () {
  "use strict";

  var api = window.ChainTrace.apiRequest;
  var charts = window.ChainTraceCharts;
  var root = document;
  var el = {
    form: root.getElementById("predict-form"),
    model: root.getElementById("p-model"),
    txid: root.getElementById("p-txid"),
    run: root.getElementById("p-run"),
    adv: root.getElementById("p-adv"),
    advBody: root.getElementById("p-adv-body"),
    wModel: root.getElementById("p-wmodel"),
    wRule: root.getElementById("p-wrule"),
    tHigh: root.getElementById("p-thigh"),
    tMed: root.getElementById("p-tmed"),
    result: root.getElementById("p-result"),
    resultHint: root.getElementById("p-result-hint"),
    refresh: root.getElementById("p-refresh"),
    rows: root.getElementById("p-recent-rows"),
    empty: root.getElementById("p-recent-empty"),
    stats: root.getElementById("p-stats"),
    statsHint: root.getElementById("p-stats-hint"),
    riskChart: root.getElementById("p-risk-chart")
  };

  // --------------------------------------------------------------- helpers
  function esc(value) {
    return String(value === null || value === undefined ? "" : value).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function pct(value, digits) {
    if (value === null || value === undefined) return "—";
    return (Number(value) * 100).toFixed(digits === undefined ? 1 : digits) + "%";
  }

  function score(value) {
    if (value === null || value === undefined) return "—";
    return Number(value).toFixed(1);
  }

  function when(iso) {
    if (!iso) return "—";
    return iso.slice(0, 19).replace("T", " ");
  }

  // ----------------------------------------------------------- predictions
  function predict(event) {
    event.preventDefault();
    if (!el.form || !el.txid) return;
    var txid = (el.txid.value || "").trim();
    if (!txid) {
      renderError("Enter a transaction id to score.");
      return;
    }
    setBusy(true);
    var body = {
      target_type: "transaction",
      txid: txid,
      model_id: el.model ? el.model.value : "active"
    };
    var config = riskConfig();
    if (config) body.risk_config = config;

    api("/api/fraud/predict", { method: "POST", body: body })
      .then(function (data) {
        renderResult(data);
        refreshRecent();
      })
      .catch(function (error) {
        renderError(error.message || "Prediction failed.");
      })
      .finally(function () { setBusy(false); });
  }

  function riskConfig() {
    if (!el.wModel) return null;
    var config = {
      model_weight: Number(el.wModel.value),
      rule_weight: Number(el.wRule.value),
      high_threshold: Number(el.tHigh.value),
      medium_threshold: Number(el.tMed.value)
    };
    if (config.medium_threshold >= config.high_threshold) {
      renderError("Medium threshold must be lower than the high threshold.");
      return null;
    }
    return config;
  }

  // -------------------------------------------------------------- rendering
  function setBusy(active) {
    if (el.run) {
      el.run.disabled = active;
      el.run.textContent = active ? "Scoring…" : "Predict";
    }
  }

  function renderError(message) {
    if (!el.result) return;
    el.resultHint.textContent = "Error";
    el.result.innerHTML =
      '<div class="notice notice-warn"><svg><use href="#i-warning"></use></svg>' +
      "<span>" + esc(message) + "</span></div>";
  }

  function renderResult(data) {
    if (!el.result) return;
    el.resultHint.textContent = "Model " + esc(data.model_version) + " · " + when(data.created_at);
    var category = data.risk_category || "low";
    var probability = Number(data.probability || 0);
    var modelScore = data.model_score === null || data.model_score === undefined ? probability * 100 : Number(data.model_score);
    var ruleScore = Number(data.rule_score || 0);
    var finalScore = Number(data.risk_score || 0);

    var html = "";
    html += '<div class="result-head">';
    html += '<div class="result-title">';
    html += '<span class="pill pill-' + esc(data.predicted_class) + '">' + esc(data.predicted_class) + "</span>";
    html += '<span class="mono strong">' + esc(data.txid) + "</span>";
    if (data.prediction_source === "anomaly") html += '<span class="pill pill-anomaly">anomaly score</span>';
    html += "</div>";
    html += '<span class="panel-hint">' + esc(data.model_name || "") + " " + esc(data.model_version || "") + "</span>";
    html += "</div>";

    html += '<div class="metric-grid" style="margin-top:16px">';
    html += metricBox("Model probability", pct(probability), "Classifier output", "");
    html += metricBox("Model score", score(modelScore), "probability × 100", "");
    html += metricBox("Rule score", score(ruleScore), "stored-fact rules", "");
    html += metricBox("Final assessment", score(finalScore), "blended", "is-" + esc(category));
    html += "</div>";

    html += '<div style="margin-top:16px">';
    html += '<div class="result-head"><span class="metric-label">Risk category</span>' +
            '<span class="pill pill-' + esc(category) + '">' + esc(category) + "</span></div>";
    html += '<div class="risk-meter"><div class="risk-meter-fill is-' + esc(category) + '" style="width:' +
            Math.max(0, Math.min(100, finalScore)) + '%"></div></div>';
    html += '<p class="help-text" style="margin-top:6px">Blend: ' +
            (Number(data.risk_weights && data.risk_weights.model) * 100).toFixed(0) + "% model · " +
            (Number(data.risk_weights && data.risk_weights.rules) * 100).toFixed(0) + "% rules" +
            " · predicted " + esc(data.predicted_class) + " at the 0.5 decision threshold.</p>";
    html += "</div>";
    html += '<div class="chart-box" style="margin-top:18px">' +
      "<h3>Risk score breakdown</h3>" +
      '<p class="chart-note">Separate model, rule and blended values on a 0–100 scale.</p>' +
      '<div id="p-score-chart" class="chart-host"></div></div>';

    el.result.innerHTML = html;
    renderScoreChart(data, modelScore, ruleScore, finalScore);
    appendContributions(data);
    appendRules(data);
    appendNotes(data);
    appendFeatureSchema(data);
  }

  function appendFeatureSchema(data) {
    var schema = data.feature_schema || {};
    if (!schema.version) return;
    var model = data.model || {};
    var wrap = document.createElement("div");
    wrap.style.marginTop = "18px";
    var heading = document.createElement("h3");
    heading.textContent = "Feature schema";
    heading.style.fontSize = "0.9rem";
    wrap.appendChild(heading);

    var summary = document.createElement("p");
    summary.className = "chart-note";
    summary.textContent = "Schema v" + schema.version + " · " +
      schema.approved_raw_feature_count + " approved raw · " +
      schema.graph_derived_feature_count + " graph-derived · " +
      schema.excluded_feature_count + " excluded · evaluation " +
      (model.split_strategy || "unknown");
    wrap.appendChild(summary);

    var warning = document.createElement("p");
    warning.className = "help-text";
    warning.textContent = schema.provenance_warning || "Feature provenance is incomplete.";
    wrap.appendChild(warning);

    var reasons = schema.excluded_feature_reasons || [];
    if (reasons.length) {
      var list = document.createElement("ul");
      list.className = "note-list";
      list.innerHTML = reasons.map(function (item) {
        return "<li>" + esc(item.reason) + " (" + esc(item.count) + ")</li>";
      }).join("");
      wrap.appendChild(list);
    }
    el.result.appendChild(wrap);
  }

  function metricBox(label, value, foot, extraClass) {
    return '<div class="metric-box ' + (extraClass || "") + '">' +
      '<span class="metric-label">' + esc(label) + "</span>" +
      '<span class="metric-value">' + esc(value) + "</span>" +
      '<span class="metric-foot">' + esc(foot) + "</span></div>";
  }

  function renderScoreChart(data, modelScore, ruleScore, finalScore) {
    var host = document.getElementById("p-score-chart");
    if (!host || !charts) return;
    if (data.probability === null || data.probability === undefined) {
      charts.emptyNote(host, "A model probability is unavailable for this anomaly score.");
      return;
    }

    charts.bars(host, {
      labels: ["Model", "Rules", "Final"],
      values: [modelScore, ruleScore, finalScore],
      max: 100,
      yTicks: [0, 0.5, 1],
      yFormat: function (tick) { return String(Math.round(tick * 100)); },
      valueFormat: function (value) { return value.toFixed(1); },
      colorFor: function (label) {
        return label === "Model" ? charts.PALETTE.cyan
          : label === "Rules" ? "#f59e0b" : charts.PALETTE.purple;
      }
    });
  }

  function appendContributions(data) {
    var items = (data.contributing_features || []).slice(0, 8);
    var wrap = document.createElement("div");
    wrap.style.marginTop = "18px";
    var heading = document.createElement("h3");
    heading.textContent = "Top contributing features";
    heading.style.fontSize = "0.9rem";
    wrap.appendChild(heading);

    var note = document.createElement("p");
    note.className = "help-text";
    note.textContent = "Attribution method: " + (data.contribution_method || "not available") + ".";
    wrap.appendChild(note);

    if (!items.length) {
      var empty = document.createElement("div");
      empty.className = "empty-state";
      empty.innerHTML = "<p>No per-feature attribution available for this algorithm.</p>";
      wrap.appendChild(empty);
      el.result.appendChild(wrap);
      return;
    }

    var maxAbs = items.reduce(function (acc, item) {
      return Math.max(acc, Math.abs(Number(item.contribution) || 0));
    }, 0) || 1;

    var list = document.createElement("div");
    list.className = "contrib-list";
    items.forEach(function (item) {
      var value = Number(item.contribution) || 0;
      var width = Math.max(2, (Math.abs(value) / maxAbs) * 50);
      var row = document.createElement("div");
      row.className = "contrib-row";
      row.innerHTML =
        '<span class="contrib-name" title="' + esc(item.group) + '">' + esc(item.feature) +
        ' <span class="contrib-group">' + esc(item.group) + "</span></span>" +
        '<span class="contrib-track"><span class="contrib-fill ' + (value >= 0 ? "up" : "down") +
        '" style="width:' + width + '%"></span></span>' +
        '<span class="contrib-value">' + value.toFixed(3) + "</span>";
      list.appendChild(row);
    });
    wrap.appendChild(list);
    el.result.appendChild(wrap);
  }

  function appendRules(data) {
    var rules = data.risk_rules || [];
    var wrap = document.createElement("div");
    wrap.style.marginTop = "18px";
    var heading = document.createElement("h3");
    heading.textContent = "Rule-based score breakdown";
    heading.style.fontSize = "0.9rem";
    wrap.appendChild(heading);
    if (!rules.length) {
      var none = document.createElement("p");
      none.className = "help-text";
      none.textContent = "No rule fired for this record (rule score 0).";
      wrap.appendChild(none);
    } else {
      var table = document.createElement("table");
      table.className = "mini-table";
      table.innerHTML = "<thead><tr><th>Rule</th><th>Detail</th><th class='num'>Weight</th></tr></thead><tbody>" +
        rules.map(function (rule) {
          return "<tr><td class='mono'>" + esc(rule.rule) + "</td><td>" + esc(rule.detail) +
            "</td><td class='num'>" + Number(rule.weight).toFixed(2) + "</td></tr>";
        }).join("") + "</tbody>";
      wrap.appendChild(table);
    }
    el.result.appendChild(wrap);
  }

  function appendNotes(data) {
    var notes = (data.notes || []).concat(data.disclaimer ? [data.disclaimer] : []);
    if (!notes.length) return;
    var wrap = document.createElement("div");
    wrap.style.marginTop = "18px";
    var list = document.createElement("ul");
    list.className = "note-list";
    list.innerHTML = notes.map(function (note) { return "<li>" + esc(note) + "</li>"; }).join("");
    wrap.appendChild(list);
    el.result.appendChild(wrap);
  }

  // --------------------------------------------------------------- recent
  function refreshRecent() {
    api("/api/fraud/predictions?limit=12")
      .then(function (rows) {
        renderRecent(rows || []);
      })
      .catch(function () { /* keep the existing table on failure */ });
  }

  function renderRecent(rows) {
    if (!el.rows) return;
    renderRiskDistribution(rows);
    if (!rows.length) {
      el.rows.innerHTML = "";
      if (el.empty) el.empty.hidden = false;
      return;
    }
    if (el.empty) el.empty.hidden = true;
    el.rows.innerHTML = rows.map(function (row) {
      return "<tr>" +
        "<td class='mono'>" + esc(row.txid) + "</td>" +
        "<td><span class='pill pill-" + esc(row.predicted_class) + "'>" + esc(row.predicted_class) + "</span></td>" +
        "<td class='num'>" + pct(row.probability) + "</td>" +
        "<td class='num'>" + score(row.risk_score) + "</td>" +
        "<td><span class='pill pill-" + esc(row.risk_category) + "'>" + esc(row.risk_category) + "</span></td>" +
        "<td class='mono'>" + esc(row.model_version) + "</td>" +
        "<td class='mono'>" + when(row.created_at) + "</td>" +
        "</tr>";
    }).join("");
    if (el.statsHint) el.statsHint.textContent = rows.length + " most recent";
  }

  function renderRiskDistribution(rows) {
    if (!el.riskChart || !charts) return;
    if (!rows.length) {
      charts.emptyNote(el.riskChart, "Run a prediction to populate this chart.");
      return;
    }

    var counts = { low: 0, medium: 0, high: 0 };
    rows.forEach(function (row) {
      if (Object.prototype.hasOwnProperty.call(counts, row.risk_category)) {
        counts[row.risk_category] += 1;
      }
    });

    charts.bars(el.riskChart, {
      labels: ["Low", "Medium", "High"],
      values: [counts.low, counts.medium, counts.high],
      yTicks: [0, 0.5, 1],
      yFormat: function (tick) {
        return String(Math.round(tick * Math.max.apply(null, [counts.low, counts.medium, counts.high, 1])));
      },
      valueFormat: function (value) { return String(Math.round(value)); },
      colorFor: function (label) {
        return label === "High" ? charts.PALETTE.illicit
          : label === "Medium" ? "#f59e0b" : charts.PALETTE.licit;
      }
    });
  }

  // ------------------------------------------------------------------ init
  function initAdvanced() {
    if (!el.adv || !el.advBody) return;
    el.adv.addEventListener("click", function () {
      var open = el.advBody.hidden;
      el.advBody.hidden = !open;
      el.adv.setAttribute("aria-expanded", String(open));
      el.adv.classList.toggle("is-open", open);
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initAdvanced();
    if (el.form) el.form.addEventListener("submit", predict);
    if (el.refresh) el.refresh.addEventListener("click", refreshRecent);
    refreshRecent();
  });

  // Export for potential report reuse.
  window.ChainTraceFraud = { predict: predict, refreshRecent: refreshRecent };
})();
