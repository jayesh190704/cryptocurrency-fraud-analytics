/* ==========================================================================
   ChainTrace — Model Evaluation page (PAGE 8)
   Trains models through POST /api/models/train, lists the registry, and renders
   the confusion matrix, ROC curve, PR curve and classification report for the
   selected model.  All values come straight from the API — nothing is invented.
   ========================================================================== */
(function () {
  "use strict";

  var api = window.ChainTrace.apiRequest;
  var charts = window.ChainTraceCharts;
  var CONFIG = window.CHAINTRACE_MODELS || {};
  var state = { evaluation: CONFIG.evaluation || {}, selected: null };

  var el = {
    form: document.getElementById("train-form"),
    algorithm: document.getElementById("m-algorithm"),
    dataset: document.getElementById("m-dataset"),
    testSize: document.getElementById("m-testsize"),
    split: document.getElementById("m-split"),
    activate: document.getElementById("m-activate"),
    adv: document.getElementById("m-adv"),
    advBody: document.getElementById("m-adv-body"),
    hyper: document.getElementById("m-hyper"),
    train: document.getElementById("m-train"),
    trainHint: document.getElementById("m-train-hint"),
    splitHint: document.getElementById("m-split-hint"),
    refresh: document.getElementById("m-refresh"),
    rows: document.getElementById("m-rows"),
    empty: document.getElementById("m-empty"),
    compareChart: document.getElementById("m-compare-chart"),
    distribution: document.getElementById("m-distribution"),
    distNote: document.getElementById("m-dist-note"),
    detail: document.getElementById("m-detail"),
    detailHint: document.getElementById("m-detail-hint"),
    detailTitle: document.getElementById("m-detail-title")
  };

  // --------------------------------------------------------------- helpers
  function esc(value) {
    return String(value === null || value === undefined ? "" : value).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function metric(value, digits) {
    if (value === null || value === undefined || value === "") return "—";
    return Number(value).toFixed(digits === undefined ? 3 : digits);
  }

  function minutes(seconds) {
    if (seconds === null || seconds === undefined) return "—";
    return Number(seconds).toFixed(2);
  }

  function when(iso) {
    return iso ? iso.slice(0, 19).replace("T", " ") : "—";
  }

  // -------------------------------------------------------------- registry
  function renderRegistry(evaluation) {
    state.evaluation = evaluation || {};
    var models = state.evaluation.models || [];
    if (!el.rows) return;

    if (!models.length) {
      el.rows.innerHTML = "";
      if (el.empty) el.empty.hidden = false;
      charts.emptyNote(el.compareChart, "Train a model to see the comparison.");
      renderDistribution(state.evaluation.class_distribution);
      return;
    }
    if (el.empty) el.empty.hidden = true;

    el.rows.innerHTML = models.map(function (model) {
      var canActivate = !model.is_active;
      return "<tr class='" + (model.is_active ? "row-active" : "") + "'>" +
        "<td class='mono'>" + esc(model.version) + "</td>" +
        "<td>" + esc(model.display_name) + "</td>" +
        "<td class='num'>" + (model.training_rows || 0) + "</td>" +
        "<td class='num'>" + (model.feature_count || 0) + "</td>" +
        "<td>" + (model.feature_schema_version ? "v" + model.feature_schema_version : "Legacy / unknown") +
          " · " + esc(model.split_strategy || "split unknown") + "</td>" +
        "<td class='num'>" + metric(model.accuracy) + "</td>" +
        "<td class='num'>" + metric(model.precision) + "</td>" +
        "<td class='num'>" + metric(model.recall) + "</td>" +
        "<td class='num'>" + metric(model.f1) + "</td>" +
        "<td class='num'>" + metric(model.roc_auc) + "</td>" +
        "<td class='num'>" + minutes(model.train_seconds) + "</td>" +
        "<td><div class='table-actions'>" +
          "<button type='button' class='tiny-btn' data-view='" + model.id + "'>View</button>" +
          "<button type='button' class='tiny-btn " + (model.is_active ? "is-active" : "") + "' data-activate='" +
            model.id + "' " + (canActivate ? "" : "disabled") + ">" +
            (model.is_active ? "Active" : "Activate") + "</button>" +
        "</div></td>" +
        "</tr>";
    }).join("");

    el.rows.querySelectorAll("[data-view]").forEach(function (button) {
      button.addEventListener("click", function () { loadDetail(button.getAttribute("data-view")); });
    });
    el.rows.querySelectorAll("[data-activate]").forEach(function (button) {
      button.addEventListener("click", function () {
        activate(button.getAttribute("data-activate"));
      });
    });

    renderCompareChart(models);
    renderDistribution(state.evaluation.class_distribution);
  }

  function renderCompareChart(models) {
    var supervised = models.filter(function (model) { return model.f1 !== null && model.f1 !== undefined; });
    if (!supervised.length) {
      charts.emptyNote(el.compareChart, "No supervised metrics to plot.");
      return;
    }
    if (window.Plotly) {
      var labels = supervised.map(function (model) {
        return model.display_name.replace(" (unsupervised)", "").replace("Classifier", "").trim();
      });
      Plotly.newPlot(el.compareChart, [
        {
          x: labels,
          y: supervised.map(function (model) { return Number(model.accuracy || 0); }),
          name: "Accuracy",
          type: "bar",
          marker: { color: "#159A9C" }
        },
        {
          x: labels,
          y: supervised.map(function (model) { return Number(model.precision || 0); }),
          name: "Precision",
          type: "bar",
          marker: { color: "#5B8DEF" }
        },
        {
          x: labels,
          y: supervised.map(function (model) { return Number(model.recall || 0); }),
          name: "Recall",
          type: "bar",
          marker: { color: "#E9A23B" }
        },
        {
          x: labels,
          y: supervised.map(function (model) { return Number(model.f1 || 0); }),
          name: "F1",
          type: "bar",
          marker: { color: "#E05D5D" }
        }
      ], {
        barmode: "group",
        margin: { l: 48, r: 12, t: 12, b: 72 },
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: "Inter, Segoe UI, sans-serif", color: "#64748B", size: 11 },
        xaxis: { tickangle: -25, gridcolor: "rgba(229,231,235,0)" },
        yaxis: { range: [0, 1], title: "Score", gridcolor: "#E5E7EB", zeroline: false },
        legend: { orientation: "h", x: 0.5, xanchor: "center", y: 1.08 }
      }, { responsive: true, displaylogo: false });
      return;
    }
    charts.bars(el.compareChart, {
      labels: supervised.map(function (model) { return model.display_name.replace(" (unsupervised)", ""); }),
      values: supervised.map(function (model) { return model.f1; }),
      max: 1,
      valueFormat: function (value) { return value.toFixed(3); },
      colorFor: function (label, index) {
        return supervised[index].is_active ? charts.PALETTE.cyan : charts.PALETTE.purple;
      }
    });
  }

  function renderDistribution(distribution) {
    if (!el.distribution) return;
    if (!distribution) {
      charts.emptyNote(el.distribution, "No processed dataset available.");
      return;
    }
    if (window.Plotly) {
      Plotly.newPlot(el.distribution, [{
        labels: ["illicit", "licit", "unknown"],
        values: [distribution.illicit || 0, distribution.licit || 0, distribution.unknown || 0],
        type: "pie",
        hole: 0.58,
        marker: { colors: ["#E05D5D", "#269B69", "#94A3B8"], line: { color: "#FFFFFF", width: 2 } },
        textinfo: "percent",
        textfont: { size: 12, color: "#243B53" },
        hovertemplate: "%{label}: %{value:,} rows (%{percent})<extra></extra>"
      }], {
        margin: { l: 12, r: 12, t: 12, b: 12 },
        paper_bgcolor: "rgba(0,0,0,0)",
        font: { family: "Inter, Segoe UI, sans-serif", color: "#64748B", size: 12 },
        showlegend: true,
        legend: { orientation: "h", x: 0.5, xanchor: "center", y: -0.02 }
      }, { responsive: true, displaylogo: false });
      if (el.distNote) {
        el.distNote.textContent = distribution.dataset +
          (distribution.is_synthetic ? " (synthetic)" : "") +
          " · " + (distribution.illicit + distribution.licit + distribution.unknown) + " rows";
      }
      return;
    }
    charts.bars(el.distribution, {
      labels: ["illicit", "licit", "unknown"],
      values: [distribution.illicit || 0, distribution.licit || 0, distribution.unknown || 0],
      yTicks: [0, 0.5, 1],
      valueFormat: function (value) { return String(Math.round(value)); },
      colorFor: function (label) {
        return label === "illicit" ? charts.PALETTE.illicit
          : label === "licit" ? charts.PALETTE.licit : "#64719a";
      }
    });
    if (el.distNote) {
      el.distNote.textContent = distribution.dataset +
        (distribution.is_synthetic ? " (synthetic)" : "") +
        " · " + (distribution.illicit + distribution.licit + distribution.unknown) + " rows";
    }
  }

  // --------------------------------------------------------------- detail
  function loadDetail(modelId) {
    el.detailHint.textContent = "Loading…";
    api("/api/models/" + modelId)
      .then(function (model) { renderDetail(model); })
      .catch(function (error) { el.detailHint.textContent = error.message || "Failed to load."; });
  }

  function renderDetail(model) {
    state.selected = model;
    var metrics = model.metrics || {};
    var schema = model.feature_schema || metrics.feature_schema || {};
    el.detailTitle.textContent = "Model detail · " + model.version;
    el.detailHint.textContent = esc(model.display_name) + " · trained " + when(model.trained_at);

    var html = '<div class="metric-grid">';
    html += box("Accuracy", metric(metrics.accuracy), "");
    html += box("Precision (illicit)", metric(metrics.precision), "");
    html += box("Recall (illicit)", metric(metrics.recall), "");
    html += box("F1 (illicit)", metric(metrics.f1), "");
    html += box("ROC-AUC", metric(metrics.roc_auc), "");
    html += box("Avg precision", metric(metrics.average_precision), "");
    html += box("Train time", minutes(metrics.train_seconds) + "s", model.training_rows + " rows");
    html += box("Test time", minutes(metrics.test_seconds) + "s", model.test_rows + " rows");
    var validation = metrics.validation || null;
    if (validation) {
      var validationScore = validation.metrics ? validation.metrics.f1 : validation.flagged_ratio;
      html += box(
        validation.metrics ? "Validation F1" : "Validation flagged",
        metric(validationScore),
        (validation.rows || 0) + " rows"
      );
    } else {
      html += box("Validation", "—", "No separate temporal validation");
    }
    html += "</div>";
    html += '<div class="notice notice-warn" style="margin-top:16px"><svg><use href="#i-warning"></use></svg>' +
      "<span>" + esc(schema.provenance_warning ||
        "Feature provenance is unavailable; this artifact is not compatible with schema v3 prediction.") +
      "</span></div>";
    html += '<div class="metric-grid" style="margin-top:12px">' +
      box("Feature schema", schema.schema_version ? "v" + schema.schema_version : "Unavailable", "") +
      box("Approved raw features", schema.approved_raw_feature_count, "schema v3 allowlist") +
      box("Graph-derived features", schema.graph_derived_feature_count, "as-of policy") +
      box("Excluded features", schema.excluded_feature_count, "raw, metadata, or conditional") +
      "</div>";
    if (schema.excluded_feature_reasons && schema.excluded_feature_reasons.length) {
      html += '<div style="margin-top:14px"><h3 style="font-size:0.9rem">Exclusion reasons</h3><ul class="note-list">' +
        schema.excluded_feature_reasons.map(function (item) {
          return "<li>" + esc(item.reason) + " (" + esc(item.count) + ")</li>";
        }).join("") + "</ul></div>";
    }
    if (metrics.split && metrics.split.strategy) {
      html += '<p class="chart-note">Evaluation split: ' +
        esc(metrics.split.strategy === "stratified"
          ? "Stratified random — not a temporal validity estimate"
          : metrics.split.strategy === "in_sample"
            ? "In-sample anomaly scoring — not a held-out evaluation"
            : "Temporal — chronological time-step holdout") + "</p>";
    }
    if (metrics.split && metrics.split.strategy === "temporal") {
      var split = metrics.split;
      html += '<p class="chart-note">Temporal periods · Train ' + esc(periodLabel(split.train)) +
        ' · Validation ' + esc(periodLabel(split.validation)) +
        ' · Test ' + esc(periodLabel(split.test)) + '</p>';
    }

    html += '<div class="chart-grid" style="margin-top:18px">';
    html += '<div class="chart-box"><h3>Confusion matrix</h3>' +
            '<p class="chart-note">Rows = actual label, columns = predicted label.</p>' +
            '<div id="d-confusion"></div></div>';
    html += '<div class="chart-box"><h3>ROC curve</h3>' +
            '<p class="chart-note">True positive rate vs false positive rate.</p>' +
            '<div id="d-roc"></div></div>';
    html += '<div class="chart-box"><h3>Precision-Recall curve</h3>' +
            '<p class="chart-note">Precision vs recall across thresholds.</p>' +
            '<div id="d-pr"></div></div>';
    html += '<div class="chart-box"><h3>Classification report</h3>' +
            '<p class="chart-note">Per-class precision / recall / F1 / support.</p>' +
            '<div id="d-report"></div></div>';
    html += "</div>";

    html += '<div style="margin-top:18px"><h3 style="font-size:0.9rem">Feature provenance</h3>' +
            '<div id="d-groups"></div></div>';

    el.detail.innerHTML = html;

    renderConfusion(metrics);
    renderCurves(metrics);
    renderReport(metrics);
    renderGroups(model);
  }

  function box(label, value, foot) {
    return '<div class="metric-box"><span class="metric-label">' + esc(label) + "</span>" +
      '<span class="metric-value">' + esc(value) + "</span>" +
      (foot ? '<span class="metric-foot">' + esc(foot) + "</span>" : "") + "</div>";
  }

  function periodLabel(period) {
    if (!period || period.time_step_min === undefined || period.time_step_max === undefined) {
      return "unavailable";
    }
    return "t" + period.time_step_min + "–t" + period.time_step_max +
      " (" + (period.rows || 0) + " rows)";
  }

  function renderConfusion(metrics) {
    var host = document.getElementById("d-confusion");
    var matrix = metrics.confusion_matrix;
    if (!host) return;
    if (!matrix || !matrix.length) {
      charts.emptyNote(host, "Not available for unsupervised models.");
      return;
    }
    charts.heatmap(host, {
      matrix: matrix,
      rowLabels: ["actual licit", "actual illicit"],
      colLabels: ["pred licit", "pred illicit"],
      xLabel: "Predicted",
      colorFor: function (value, intensity) {
        return "rgba(124, 58, 237, " + (0.14 + 0.76 * intensity).toFixed(3) + ")";
      }
    });
  }

  function renderCurves(metrics) {
    var roc = document.getElementById("d-roc");
    var pr = document.getElementById("d-pr");
    var rocPoints = (metrics.roc_curve && metrics.roc_curve.x || []).map(function (x, i) {
      return { x: x, y: metrics.roc_curve.y[i] };
    });
    if (roc) {
      if (!rocPoints.length) charts.emptyNote(roc, "ROC curve requires both classes in the test split.");
      else charts.line(roc, {
        series: [{ points: rocPoints, color: charts.PALETTE.cyan }],
        diagonal: true, xLabel: "False positive rate", yLabel: "True positive rate"
      });
    }
    var prPoints = (metrics.pr_curve && metrics.pr_curve.x || []).map(function (x, i) {
      return { x: x, y: metrics.pr_curve.y[i] };
    });
    if (pr) {
      if (!prPoints.length) charts.emptyNote(pr, "PR curve requires both classes in the test split.");
      else charts.line(pr, {
        series: [{ points: prPoints, color: charts.PALETTE.purple }],
        xLabel: "Recall", yLabel: "Precision"
      });
    }
  }

  function renderReport(metrics) {
    var host = document.getElementById("d-report");
    var report = metrics.classification_report;
    if (!host) return;
    if (!report) {
      charts.emptyNote(host, "Not available for unsupervised models.");
      return;
    }
    var keys = ["licit", "illicit", "macro avg", "weighted avg"];
    var rows = keys.filter(function (k) { return report[k]; }).map(function (k) {
      var row = report[k];
      return "<tr><td>" + esc(k) + "</td>" +
        "<td class='num'>" + metric(row.precision) + "</td>" +
        "<td class='num'>" + metric(row.recall) + "</td>" +
        "<td class='num'>" + metric(row["f1-score"]) + "</td>" +
        "<td class='num'>" + (row.support === undefined ? "—" : Math.round(row.support)) + "</td></tr>";
    }).join("");
    host.innerHTML = "<table class='mini-table'><thead><tr><th>Class</th>" +
      "<th class='num'>Precision</th><th class='num'>Recall</th><th class='num'>F1</th>" +
      "<th class='num'>Support</th></tr></thead><tbody>" + rows + "</tbody></table>";
  }

  function renderGroups(model) {
    var host = document.getElementById("d-groups");
    var names = model.feature_names || [];
    if (!host) return;
    if (!names.length) { charts.emptyNote(host, "Feature names unavailable."); return; }
    var groups = { dataset: 0, degree: 0, neighbourhood: 0, centrality: 0, temporal: 0 };
    var engineered = { in_degree: "degree", out_degree: "degree", total_degree: "degree",
      unique_neighbours: "neighbourhood", avg_neighbour_degree: "neighbourhood",
      pagerank: "centrality", time_step: "temporal" };
    names.forEach(function (name) { if (engineered[name]) groups[engineered[name]] += 1; });
    groups.dataset = names.length - (groups.degree + groups.neighbourhood + groups.centrality + groups.temporal);
    host.innerHTML = "<table class='mini-table'><thead><tr><th>Group</th><th class='num'>Features</th>" +
      "</tr></thead><tbody>" +
      Object.keys(groups).map(function (group) {
        return "<tr><td>" + esc(group) + "</td><td class='num'>" + groups[group] + "</td></tr>";
      }).join("") + "</tbody></table>";
  }

  // ---------------------------------------------------------------- train
  function train(event) {
    event.preventDefault();
    if (!el.form) return;
    var body = {
      algorithm: el.algorithm ? el.algorithm.value : "random_forest",
      dataset_id: el.dataset ? el.dataset.value : "latest",
      test_size: el.testSize ? Number(el.testSize.value) : 0.3,
      split_strategy: el.split ? el.split.value : "temporal",
      activate: el.activate ? el.activate.value === "true" : false
    };
    if (el.hyper && el.hyper.value.trim()) {
      try {
        body.hyperparameters = JSON.parse(el.hyper.value);
      } catch (error) {
        setTraining(false, "Hyperparameters must be valid JSON.");
        return;
      }
    }

    setTraining(true, "Training…");
    api("/api/models/train", { method: "POST", body: body })
      .then(function (model) {
        var metrics = model.metrics || {};
        var validation = metrics.validation && metrics.validation.metrics;
        var validationText = validation
          ? " · validation F1 " + metric(validation.f1)
          : "";
        setTraining(false, "Trained " + model.version + " (test F1 " +
          metric(metrics.f1) + validationText + ").");
        return api("/api/models/evaluation");
      })
      .then(function (evaluation) {
        renderRegistry(evaluation);
        if (evaluation && evaluation.models && evaluation.models.length) {
          loadDetail(evaluation.models[0].id);
        }
      })
      .catch(function (error) {
        setTraining(false, error.message || "Training failed.");
      });
  }

  function setTraining(active, message) {
    if (el.train) {
      el.train.disabled = active;
      el.train.textContent = active ? "Training…" : "Train model";
    }
    if (el.trainHint && message) el.trainHint.textContent = message;
  }

  function activate(modelId) {
    api("/api/models/" + modelId + "/activate", { method: "POST", body: {} })
      .then(function () { return api("/api/models/evaluation"); })
      .then(function (evaluation) {
        renderRegistry(evaluation);
        loadDetail(modelId);
      })
      .catch(function (error) {
        if (el.detailHint) el.detailHint.textContent = error.message || "Activation failed.";
      });
  }

  function refresh() {
    api("/api/models/evaluation")
      .then(function (evaluation) { renderRegistry(evaluation); })
      .catch(function () { /* keep previous view */ });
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

  function updateSplitHint() {
    if (!el.splitHint || !el.split) return;
    el.splitHint.textContent = el.split.value === "temporal"
      ? "Temporal uses earlier steps for training, the next 15% for validation, and the latest selected fraction for final testing. Graph features use only edges available by each transaction's time step."
      : "Stratified randomly separates labelled rows. Choose temporal to evaluate later time steps against earlier training data.";
  }

  document.addEventListener("DOMContentLoaded", function () {
    initAdvanced();
    if (el.form) el.form.addEventListener("submit", train);
    if (el.split) el.split.addEventListener("change", updateSplitHint);
    if (el.refresh) el.refresh.addEventListener("click", refresh);
    updateSplitHint();
    renderRegistry(state.evaluation);
    var first = (state.evaluation.models || [])[0];
    if (first) loadDetail(first.id);
  });
})();
