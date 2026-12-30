/* ==========================================================================
   ChainTrace — Reports page (PAGE 9)
   Generates investigation artefacts (PDF / CSV / JSON / graph image) through
   the JSON API, lists what has been produced, and previews or downloads it.

   Honesty note: every figure shown comes from the server.  A format that could
   not be produced is listed as *failed* with its real reason, never hidden.
   ========================================================================== */
(function () {
  "use strict";

  var CONFIG = window.CHAINTRACE_REPORTS || {};
  var previewImageUrl = null;

  var el = {
    stats: {
      total: document.getElementById("rstat-total"),
      pdf: document.getElementById("rstat-pdf"),
      data: document.getElementById("rstat-data"),
      graph: document.getElementById("rstat-graph")
    },
    filterForm: document.getElementById("report-filters"),
    filterCase: document.getElementById("filter-case"),
    filterReset: document.getElementById("filter-reset"),
    rows: document.getElementById("report-rows"),
    empty: document.getElementById("report-empty"),
    hint: document.getElementById("report-hint"),
    generateForm: document.getElementById("generate-form"),
    gCase: document.getElementById("g-case"),
    gSubmit: document.getElementById("g-submit"),
    generateStatus: document.getElementById("generate-status"),
    previewPanel: document.getElementById("preview-panel"),
    previewTitle: document.getElementById("preview-title"),
    previewBody: document.getElementById("preview-body"),
    previewClose: document.getElementById("preview-close"),
    pagination: document.getElementById("report-pagination"),
    prev: document.getElementById("report-prev"),
    next: document.getElementById("report-next"),
    pageLabel: document.getElementById("report-page-label")
  };

  var pageState = { page: 1, pageSize: 25, totalPages: 1 };

  function esc(value) {
    return String(value === null || value === undefined ? "" : value).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function timestamp(value) {
    return value ? esc(String(value).replace("T", " ").slice(0, 16)) : "—";
  }

  function statusPill(report) {
    if (report.status === "ready") {
      return '<span class="pill pill-ready">ready</span>';
    }
    return '<span class="pill pill-failed" title="' + esc(report.error_message || "") + '">failed</span>';
  }

  function renderRows(items) {
    if (!items.length) {
      el.rows.innerHTML = "";
      el.empty.hidden = false;
      el.hint.textContent = "No matching reports";
      return;
    }
    el.empty.hidden = true;
    el.hint.textContent = items.length + " report(s)";
    el.rows.innerHTML = items.map(function (report) {
      var actions = "";
      if (report.status === "ready") {
        actions += '<a class="tiny-btn" href="' + esc(report.download_url) + '">Download</a> ';
      }
      actions += '<button type="button" class="tiny-btn" data-preview="' + esc(report.id) + '">Preview</button>';
      return "<tr>" +
        '<td class="num">#' + esc(report.id) + "</td>" +
        '<td title="' + esc(report.investigation_title) + '">' +
          '<a href="/investigations/' + esc(report.investigation_id) + '">#' + esc(report.investigation_id) + "</a> " +
          esc((report.investigation_title || "—").slice(0, 28)) +
        "</td>" +
        "<td>" + esc(report.format_label) + "</td>" +
        "<td>" + statusPill(report) + "</td>" +
        '<td class="num">' + esc(report.size_label) + "</td>" +
        "<td>" + esc(report.author || "—") + "</td>" +
        "<td>" + timestamp(report.created_at) + "</td>" +
        "<td>" + actions + "</td>" +
        "</tr>";
    }).join("");
  }

  function renderStats(stats) {
    if (!stats) return;
    if (el.stats.total) el.stats.total.textContent = stats.total;
    if (el.stats.pdf) el.stats.pdf.textContent = stats.by_format.pdf;
    if (el.stats.data) el.stats.data.textContent = stats.by_format.csv + stats.by_format.json;
    if (el.stats.graph) el.stats.graph.textContent = stats.by_format.graph;
  }

  function loadReports() {
    var params = [];
    params.push("page=" + encodeURIComponent(pageState.page));
    params.push("page_size=" + encodeURIComponent(pageState.pageSize));
    if (el.filterCase && el.filterCase.value) {
      params.push("investigation_id=" + encodeURIComponent(el.filterCase.value));
    }
    var url = "/api/reports" + (params.length ? "?" + params.join("&") : "");
    el.hint.textContent = "Loading…";
    fetch(url, { headers: { "Accept": "application/json" }, credentials: "same-origin" })
      .then(function (response) {
        return response.json().then(function (payload) {
          if (!response.ok || payload.success === false) {
            throw new Error(payload.error && payload.error.message
              ? payload.error.message
              : "Could not load reports");
          }
          return payload;
        });
      })
      .then(function (payload) {
        renderRows(payload.data || []);
        var meta = payload.meta || {};
        pageState.totalPages = meta.total_pages || 1;
        pageState.page = meta.page || pageState.page;
        if (el.pagination) el.pagination.hidden = pageState.totalPages <= 1;
        if (el.pageLabel) el.pageLabel.textContent =
          "Page " + pageState.page + " of " + pageState.totalPages;
        if (el.prev) el.prev.disabled = !meta.has_previous;
        if (el.next) el.next.disabled = !meta.has_next;
      })
      .catch(function (err) {
        el.hint.textContent = "Could not load reports";
        el.empty.hidden = false;
        el.empty.innerHTML = '<p class="flash flash-error" style="display:inline-block">' +
          esc(err.message || "Request failed.") + "</p>";
      });
  }

  function selectedFormats() {
    return Array.prototype.slice
      .call(document.querySelectorAll(".format-box:checked"))
      .map(function (box) { return box.value; });
  }

  function generate(event) {
    event.preventDefault();
    var investigationId = el.gCase ? el.gCase.value : "";
    var formats = selectedFormats();

    if (!investigationId) {
      showGenerateStatus("Select an investigation first.", true);
      return;
    }
    if (!formats.length) {
      showGenerateStatus("Choose at least one format.", true);
      return;
    }

    el.gSubmit.disabled = true;
    showGenerateStatus("Generating…", false);
    window.ChainTrace.apiRequest("/api/reports/generate", {
      method: "POST",
      body: { investigation_id: parseInt(investigationId, 10), formats: formats }
    })
      .then(function (created) {
        var ready = created.filter(function (r) { return r.status === "ready"; }).length;
        var failed = created.length - ready;
        if (failed) {
          showGenerateStatus(
            "Generated " + ready + " of " + created.length +
            " artefact(s); " + failed + " failed (see the list for the reason).",
            true
          );
        } else {
          showGenerateStatus("Generated " + ready + " artefact(s) for case #" + investigationId + ".", false);
        }
        el.gSubmit.disabled = false;
        if (el.filterCase) el.filterCase.value = investigationId;
        loadReports();
      })
      .catch(function (err) {
        el.gSubmit.disabled = false;
        showGenerateStatus(err.message || "Could not generate the report.", true);
      });
  }

  function showGenerateStatus(message, isError) {
    el.generateStatus.hidden = false;
    el.generateStatus.textContent = message;
    el.generateStatus.className = isError ? "flash flash-error" : "search-help muted";
  }

  function openPreview(reportId) {
    el.previewPanel.hidden = false;
    el.previewTitle.textContent = "Preview — report #" + reportId;
    el.previewBody.innerHTML = '<p class="muted">Loading…</p>';
    window.ChainTrace.apiRequest("/api/reports/" + encodeURIComponent(reportId) + "/preview")
      .then(renderPreview)
      .catch(function (err) {
        el.previewBody.innerHTML = '<p class="flash flash-error" style="display:inline-block">' +
          esc(err.message || "Could not load the preview.") + "</p>";
      });
  }

  function renderPreview(result) {
    if (previewImageUrl) {
      URL.revokeObjectURL(previewImageUrl);
      previewImageUrl = null;
    }
    var kind = result.kind;
    if (kind === "json") {
      el.previewBody.innerHTML = '<pre class="preview-code">' +
        esc(JSON.stringify(result.data, null, 2)) + "</pre>";
    } else if (kind === "csv") {
      el.previewBody.innerHTML = '<pre class="preview-code">' + esc(result.text) + "</pre>";
    } else if (kind === "svg") {
      if (typeof result.svg !== "string") {
        el.previewBody.textContent = "The graph preview is unavailable.";
        return;
      }
      var image = document.createElement("img");
      image.className = "preview-svg";
      image.alt = "Investigation graph preview";
      previewImageUrl = URL.createObjectURL(
        new Blob([result.svg], { type: "image/svg+xml" })
      );
      image.src = previewImageUrl;
      el.previewBody.replaceChildren(image);
    } else {
      el.previewBody.innerHTML = '<p class="muted">' + esc(result.note || "No inline preview is available.") + "</p>";
    }
  }

  function closePreview() {
    el.previewPanel.hidden = true;
    if (previewImageUrl) {
      URL.revokeObjectURL(previewImageUrl);
      previewImageUrl = null;
    }
    el.previewBody.innerHTML = "";
  }

  // ------------------------------------------------------------------ wire
  if (el.filterForm) {
    el.filterForm.addEventListener("submit", function (event) {
      event.preventDefault();
      pageState.page = 1;
      loadReports();
    });
  }
  if (el.filterReset) {
    el.filterReset.addEventListener("click", function () {
      if (el.filterCase) el.filterCase.value = "";
      pageState.page = 1;
      loadReports();
    });
  }
  if (el.prev) {
    el.prev.addEventListener("click", function () {
      if (pageState.page > 1) {
        pageState.page -= 1;
        loadReports();
      }
    });
  }
  if (el.next) {
    el.next.addEventListener("click", function () {
      pageState.page += 1;
      loadReports();
    });
  }
  if (el.generateForm) {
    el.generateForm.addEventListener("submit", generate);
  }
  if (el.rows) {
    el.rows.addEventListener("click", function (event) {
      var button = event.target.closest("[data-preview]");
      if (button) openPreview(button.getAttribute("data-preview"));
    });
  }
  if (el.previewClose) {
    el.previewClose.addEventListener("click", closePreview);
  }

  renderStats(CONFIG.stats || null);
})();
