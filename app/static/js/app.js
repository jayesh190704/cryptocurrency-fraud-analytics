/* ==========================================================================
   ChainTrace — shared front-end helpers
   ========================================================================== */
(function () {
  "use strict";

  /** Read the CSRF token embedded by base.html. */
  function csrfToken() {
    var meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
  }

  /**
   * Small fetch wrapper for the JSON API.
   * Adds the CSRF header and normalises the {success, data, error} envelope.
   */
  async function apiRequest(url, options) {
    var opts = options || {};
    var headers = Object.assign(
      { "X-CSRFToken": csrfToken(), "Accept": "application/json" },
      opts.headers || {}
    );
    var body = opts.body;
    if (body && typeof body === "object" && !(body instanceof FormData)) {
      headers["Content-Type"] = "application/json";
      body = JSON.stringify(body);
    }

    var response = await fetch(url, {
      method: opts.method || "GET",
      headers: headers,
      body: body,
      credentials: "same-origin"
    });

    var payload = null;
    try {
      payload = await response.json();
    } catch (err) {
      payload = null;
    }

    if (!response.ok || (payload && payload.success === false)) {
      var message = (payload && payload.error && payload.error.message) || "Request failed.";
      var error = new Error(message);
      error.status = response.status;
      error.code = payload && payload.error ? payload.error.code : null;
      throw error;
    }
    return payload ? payload.data : null;
  }

  /** Allow flash messages to be dismissed manually. */
  function initFlashDismiss() {
    document.querySelectorAll("[data-dismiss]").forEach(function (button) {
      button.addEventListener("click", function () {
        var flash = button.closest(".flash");
        if (flash) flash.remove();
      });
    });
  }

  /** Sidebar drawer toggle for narrow viewports. */
  function initSidebarToggle() {
    var toggle = document.querySelector("[data-sidebar-toggle]");
    var sidebar = document.getElementById("sidebar");
    if (!toggle || !sidebar) return;

    function setOpen(isOpen) {
      sidebar.classList.toggle("is-open", isOpen);
      document.body.classList.toggle("nav-open", isOpen);
      toggle.setAttribute("aria-expanded", String(isOpen));
    }

    toggle.addEventListener("click", function () {
      setOpen(!sidebar.classList.contains("is-open"));
    });
    sidebar.querySelectorAll("a[href], button[type='submit']").forEach(function (item) {
      item.addEventListener("click", function () {
        setOpen(false);
      });
    });
    document.addEventListener("click", function (event) {
      if (
        document.body.classList.contains("nav-open") &&
        !sidebar.contains(event.target) &&
        !toggle.contains(event.target)
      ) {
        setOpen(false);
      }
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && sidebar.classList.contains("is-open")) {
        setOpen(false);
        toggle.focus();
      }
    });
    window.addEventListener("resize", function () {
      if (window.innerWidth > 820 && sidebar.classList.contains("is-open")) {
        setOpen(false);
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initFlashDismiss();
    initSidebarToggle();
  });

  // Exposed for later phases (search, graph, tracing, reports).
  window.ChainTrace = { apiRequest: apiRequest, csrfToken: csrfToken };
})();
