/* ==========================================================================
   ChainTrace — Investigations list page
   Lists stored cases, filters them through the JSON API, keeps the header
   counts in sync and creates a new case.

   Honesty note: every number shown here is a real count returned by the
   server; the page never invents a statistic.
   ========================================================================== */
(function () {
  "use strict";

  var CONFIG = window.CHAINTRACE_INVESTIGATIONS || {};

  var el = {
    stats: {
      total: document.getElementById("stat-total"),
      open: document.getElementById("stat-open"),
      high: document.getElementById("stat-high"),
      trace: document.getElementById("stat-trace")
    },
    filters: document.getElementById("case-filters"),
    status: document.getElementById("filter-status"),
    query: document.getElementById("filter-query"),
    reset: document.getElementById("filter-reset"),
    rows: document.getElementById("case-rows"),
    empty: document.getElementById("case-empty"),
    hint: document.getElementById("case-hint"),
    createForm: document.getElementById("create-form"),
    cTitle: document.getElementById("c-title"),
    cTxid: document.getElementById("c-txid"),
    cAddress: document.getElementById("c-address"),
    cStatus: document.getElementById("c-status"),
    cRisk: document.getElementById("c-risk"),
    cAssignee: document.getElementById("c-assignee"),
    cDescription: document.getElementById("c-description"),
    cNote: document.getElementById("c-note"),
    cSubmit: document.getElementById("c-submit"),
    createStatus: document.getElementById("create-status"),
    pagination: document.getElementById("case-pagination"),
    prev: document.getElementById("case-prev"),
    next: document.getElementById("case-next"),
    pageLabel: document.getElementById("case-page-label")
  };

  var pageState = { page: 1, pageSize: 25, totalPages: 1 };

  function esc(value) {
    return String(value === null || value === undefined ? "" : value).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function pill(status) {
    return '<span class="pill pill-' + esc(String(status).replace(/_/g, "-")) + '">' +
      esc(String(status).replace(/_/g, " ")) + "</span>";
  }

  function startingPoint(item) {
    var value = item.start_txid || item.start_address || "—";
    var short = value.length > 22 ? value.slice(0, 10) + "…" + value.slice(-8) : value;
    return '<span class="mono" title="' + esc(value) + '">' + esc(short) + "</span>";
  }

  function timestamp(value) {
    return value ? esc(String(value).replace("T", " ").slice(0, 16)) : "—";
  }

  function renderRows(items) {
    if (!items.length) {
      el.rows.innerHTML = "";
      el.empty.hidden = false;
      el.hint.textContent = "No matching cases";
      return;
    }
    el.empty.hidden = true;
    el.hint.textContent = items.length + " case(s)";
    el.rows.innerHTML = items.map(function (item) {
      return "<tr>" +
        '<td class="num">#' + esc(item.id) + "</td>" +
        "<td>" + esc(item.title) + "</td>" +
        "<td>" + pill(item.status) + "</td>" +
        "<td>" + esc(item.risk_level) + "</td>" +
        "<td>" + startingPoint(item) + "</td>" +
        '<td class="num">' + esc(item.transaction_count) + " tx · " + esc(item.note_count) + " notes</td>" +
        "<td>" + timestamp(item.updated_at) + "</td>" +
        '<td><a class="tiny-btn" href="/investigations/' + esc(item.id) + '">Open</a></td>' +
        "</tr>";
    }).join("");
  }

  function renderStats(stats) {
    if (!stats) return;
    if (el.stats.total) el.stats.total.textContent = stats.total;
    if (el.stats.open) el.stats.open.textContent = stats.open;
    if (el.stats.high) el.stats.high.textContent = stats.high_risk;
    if (el.stats.trace) el.stats.trace.textContent = stats.with_trace;
  }

  var lastStats = CONFIG.stats || null;

  function loadCases() {
    var params = [];
    params.push("page=" + encodeURIComponent(pageState.page));
    params.push("page_size=" + encodeURIComponent(pageState.pageSize));
    if (el.status.value) params.push("status=" + encodeURIComponent(el.status.value));
    if (el.query.value.trim()) params.push("q=" + encodeURIComponent(el.query.value.trim()));
    var url = "/api/investigations" + (params.length ? "?" + params.join("&") : "");
    el.hint.textContent = "Loading…";
    fetch(url, { headers: { "Accept": "application/json" }, credentials: "same-origin" })
      .then(function (response) {
        return response.json().then(function (payload) {
          if (!response.ok || payload.success === false) {
            throw new Error(payload.error && payload.error.message
              ? payload.error.message
              : "Could not load cases");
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
        el.hint.textContent = "Could not load cases";
        el.empty.hidden = false;
        el.empty.innerHTML = '<p class="flash flash-error" style="display:inline-block">' +
          esc(err.message || "Request failed.") + "</p>";
      });
  }

  function createCase(event) {
    event.preventDefault();
    var payload = {
      title: el.cTitle.value.trim(),
      status: el.cStatus.value,
      risk_level: el.cRisk.value
    };
    if (el.cTxid.value.trim()) payload.start_txid = el.cTxid.value.trim();
    if (el.cAddress.value.trim()) payload.start_address = el.cAddress.value.trim();
    if (el.cAssignee.value) payload.assigned_to = parseInt(el.cAssignee.value, 10);
    if (el.cDescription.value.trim()) payload.description = el.cDescription.value.trim();
    if (el.cNote.value.trim()) payload.initial_note = el.cNote.value.trim();

    if (!payload.title) {
      showCreateStatus("A title is required.", true);
      return;
    }

    el.cSubmit.disabled = true;
    showCreateStatus("Creating…", false);
    window.ChainTrace.apiRequest("/api/investigations", { method: "POST", body: payload })
      .then(function (created) {
        showCreateStatus("Created case #" + created.id + " — opening…", false);
        window.location.href = "/investigations/" + created.id;
      })
      .catch(function (err) {
        el.cSubmit.disabled = false;
        showCreateStatus(err.message || "Could not create the investigation.", true);
      });
  }

  function showCreateStatus(message, isError) {
    el.createStatus.hidden = false;
    el.createStatus.textContent = message;
    el.createStatus.className = isError ? "flash flash-error" : "search-help muted";
  }

  // ------------------------------------------------------------------ wire
  if (el.filters) {
    el.filters.addEventListener("submit", function (event) {
      event.preventDefault();
      pageState.page = 1;
      loadCases();
    });
  }
  if (el.reset) {
    el.reset.addEventListener("click", function () {
      el.status.value = "";
      el.query.value = "";
      pageState.page = 1;
      loadCases();
    });
  }
  if (el.prev) {
    el.prev.addEventListener("click", function () {
      if (pageState.page > 1) {
        pageState.page -= 1;
        loadCases();
      }
    });
  }
  if (el.next) {
    el.next.addEventListener("click", function () {
      pageState.page += 1;
      loadCases();
    });
  }
  if (el.createForm) {
    el.createForm.addEventListener("submit", createCase);
  }

  renderStats(lastStats);
})();
