/* ==========================================================================
   ChainTrace — offline SVG chart helpers
   --------------------------------------------------------------------------
   The platform ships with no CDN dependencies (the Content-Security-Policy is
   'self'-only), so the model-evaluation charts are rendered as hand-built SVG.
   Every chart takes plain numbers and draws them verbatim — no smoothing, no
   interpolation and no invented points.
   ========================================================================== */
(function () {
  "use strict";

  var NS = "http://www.w3.org/2000/svg";
  var PALETTE = {
    illicit: "#c64052",
    licit: "#17845b",
    accent: "#3478e5",
    purple: "#6654d9",
    cyan: "#07889b",
    grid: "rgba(72, 91, 124, 0.12)",
    axis: "rgba(72, 91, 124, 0.36)"
  };

  function svgEl(name, attrs) {
    var node = document.createElementNS(NS, name);
    Object.keys(attrs || {}).forEach(function (key) {
      node.setAttribute(key, attrs[key]);
    });
    return node;
  }

  function text(x, y, content, attrs) {
    var node = svgEl("text", Object.assign({ x: x, y: y }, attrs || {}));
    node.textContent = content;
    return node;
  }

  function clear(container) {
    while (container.firstChild) container.removeChild(container.firstChild);
  }

  function emptyNote(container, message) {
    clear(container);
    var box = document.createElement("div");
    box.className = "empty-state";
    var p = document.createElement("p");
    p.textContent = message || "No data available.";
    box.appendChild(p);
    container.appendChild(box);
  }

  function base(width, height, pad) {
    var svg = svgEl("svg", {
      viewBox: "0 0 " + width + " " + height,
      class: "chart-svg",
      role: "img",
      preserveAspectRatio: "xMidYMid meet"
    });
    svg.appendChild(svgEl("rect", { x: 0, y: 0, width: width, height: height, fill: "transparent" }));
    return { svg: svg, inner: { w: width - pad.left - pad.right, h: height - pad.top - pad.bottom }, pad: pad };
  }

  function axes(frame, opts) {
    var pad = frame.pad;
    var x0 = pad.left;
    var y0 = pad.top + frame.inner.h;
    frame.svg.appendChild(svgEl("line", { x1: x0, y1: y0, x2: x0 + frame.inner.w, y2: y0, stroke: PALETTE.axis, "stroke-width": 1 }));
    frame.svg.appendChild(svgEl("line", { x1: x0, y1: pad.top, x2: x0, y2: y0, stroke: PALETTE.axis, "stroke-width": 1 }));
    (opts.xTicks || []).forEach(function (tick) {
      var x = x0 + frame.inner.w * tick;
      frame.svg.appendChild(text(x, y0 + 12, opts.xFormat ? opts.xFormat(tick) : tick, { "text-anchor": "middle" }));
    });
    (opts.yTicks || []).forEach(function (tick) {
      var y = y0 - frame.inner.h * tick;
      frame.svg.appendChild(svgEl("line", { x1: x0, y1: y, x2: x0 + frame.inner.w, y2: y, stroke: PALETTE.grid, "stroke-width": 1 }));
      frame.svg.appendChild(text(x0 - 6, y + 3, opts.yFormat ? opts.yFormat(tick) : tick, { "text-anchor": "end" }));
    });
    if (opts.xLabel) frame.svg.appendChild(text(pad.left + frame.inner.w / 2, pad.top + frame.inner.h + 26, opts.xLabel, { "text-anchor": "middle", class: "axis-label" }));
    if (opts.yLabel) {
      var label = text(12, pad.top + frame.inner.h / 2, opts.yLabel, { "text-anchor": "middle", class: "axis-label", transform: "rotate(-90 12 " + (pad.top + frame.inner.h / 2) + ")" });
      frame.svg.appendChild(label);
    }
    return { x0: x0, y0: y0 };
  }

  function barPath(frame, x0, y0, x1, y1, color) {
    var x = Math.min(x0, x1);
    var w = Math.max(1, Math.abs(x1 - x0));
    var y = Math.min(y0, y1);
    var h = Math.max(1, Math.abs(y1 - y0));
    frame.svg.appendChild(svgEl("rect", { x: x, y: y, width: w, height: h, fill: color, rx: 3 }));
  }

  /* --------------------------------------------------------------- pie/donut -- */
  function pie(container, options) {
    var labels = options.labels || [];
    var values = (options.values || []).map(function (value) { return Math.max(0, Number(value) || 0); });
    var total = values.reduce(function (sum, value) { return sum + value; }, 0);
    if (!labels.length || total <= 0) return emptyNote(container, options.emptyMessage);

    var width = 360;
    var height = 260;
    var cx = 180;
    var cy = 126;
    var outer = 82;
    var inner = options.donut === false ? 0 : 46;
    var svg = svgEl("svg", {
      viewBox: "0 0 " + width + " " + height,
      class: "chart-svg model-pie-svg",
      role: "img",
      preserveAspectRatio: "xMidYMid meet"
    });

    var start = -Math.PI / 2;
    values.forEach(function (value, index) {
      if (value <= 0) return;
      var angle = (value / total) * Math.PI * 2;
      var end = start + angle;
      var x1 = cx + outer * Math.cos(start);
      var y1 = cy + outer * Math.sin(start);
      var x2 = cx + outer * Math.cos(end);
      var y2 = cy + outer * Math.sin(end);
      var large = angle > Math.PI ? 1 : 0;
      var d;

      if (inner > 0) {
        var ix1 = cx + inner * Math.cos(start);
        var iy1 = cy + inner * Math.sin(start);
        var ix2 = cx + inner * Math.cos(end);
        var iy2 = cy + inner * Math.sin(end);
        d = "M " + x1 + " " + y1 +
            " A " + outer + " " + outer + " 0 " + large + " 1 " + x2 + " " + y2 +
            " L " + ix2 + " " + iy2 +
            " A " + inner + " " + inner + " 0 " + large + " 0 " + ix1 + " " + iy1 +
            " Z";
      } else {
        d = "M " + cx + " " + cy + " L " + x1 + " " + y1 +
            " A " + outer + " " + outer + " 0 " + large + " 1 " + x2 + " " + y2 +
            " Z";
      }

      var color = options.colorFor ? options.colorFor(labels[index], index) : PALETTE.purple;
      svg.appendChild(svgEl("path", {
        d: d,
        fill: color,
        stroke: "#ffffff",
        "stroke-width": 2
      }));
      start = end;
    });

    if (inner > 0) {
      svg.appendChild(text(cx, cy - 2, String(total), {
        "text-anchor": "middle",
        "font-size": "20",
        "font-weight": "700",
        fill: "#17233b"
      }));
      svg.appendChild(text(cx, cy + 18, "Rows", {
        "text-anchor": "middle",
        "font-size": "11",
        fill: "#64748b"
      }));
    }

    clear(container);
    container.appendChild(svg);

    var legend = document.createElement("div");
    legend.className = "chart-legend";
    labels.forEach(function (label, index) {
      if (values[index] <= 0) return;
      var item = document.createElement("span");
      item.className = "legend-item";
      var swatch = document.createElement("i");
      swatch.className = "swatch";
      swatch.style.background = options.colorFor ? options.colorFor(label, index) : PALETTE.purple;
      item.appendChild(swatch);
      item.appendChild(document.createTextNode(label + ": " + values[index].toLocaleString()));
      legend.appendChild(item);
    });
    container.appendChild(legend);
  }

  /* ---------------------------------------------------------------- bars -- */
  function horizontalBars(container, options) {
    var labels = options.labels || [];
    var values = options.values || [];
    if (!labels.length) return emptyNote(container, options.emptyMessage);
    if (!values.some(function (value) { return Number(value) > 0; })) {
      return emptyNote(container, options.emptyMessage);
    }

    var width = 520;
    var height = 250;
    var pad = { top: 18, right: 62, bottom: 18, left: 112 };
    var frame = base(width, height, pad);
    var maxValue = options.max !== undefined ? options.max : Math.max.apply(null, values.concat([0]));
    if (maxValue <= 0) maxValue = 1;

    frame.inner.w;
    var rowHeight = frame.inner.h / labels.length;
    var barHeight = Math.min(42, rowHeight * 0.52);

    labels.forEach(function (label, index) {
      var value = Number(values[index]) || 0;
      var yCenter = pad.top + rowHeight * (index + 0.5);
      var barWidth = frame.inner.w * (value / maxValue);
      var color = options.colorFor ? options.colorFor(label, index) : PALETTE.purple;

      frame.svg.appendChild(text(pad.left - 10, yCenter + 4, label, {
        "text-anchor": "end",
        "font-size": "11",
        "font-weight": "600"
      }));
      frame.svg.appendChild(svgEl("rect", {
        x: pad.left,
        y: yCenter - barHeight / 2,
        width: frame.inner.w,
        height: barHeight,
        rx: 6,
        fill: "rgba(126, 148, 210, 0.10)"
      }));
      frame.svg.appendChild(svgEl("rect", {
        x: pad.left,
        y: yCenter - barHeight / 2,
        width: Math.max(value > 0 ? 2 : 0, barWidth),
        height: barHeight,
        rx: 6,
        fill: color
      }));
      frame.svg.appendChild(text(pad.left + barWidth + 8, yCenter + 4,
        options.valueFormat ? options.valueFormat(value) : String(value),
        { "text-anchor": "start", "font-size": "11", "font-weight": "700" }
      ));
    });

    clear(container);
    container.appendChild(frame.svg);
  }

  function bars(container, options) {
    var labels = options.labels || [];
    var values = options.values || [];
    if (!labels.length) return emptyNote(container, options.emptyMessage);
    if (!values.some(function (value) { return Number(value) > 0; })) {
      return emptyNote(container, options.emptyMessage);
    }
    var width = 520;
    var height = 250;
    var maxValue = options.max !== undefined ? options.max : Math.max.apply(null, values.concat([0]));
    if (maxValue <= 0) maxValue = 1;
    var maxLabel = options.valueFormat
      ? options.valueFormat(maxValue)
      : String(maxValue);
    var pad = { top: 14, right: 16, bottom: 46, left: Math.max(44, maxLabel.length * 7 + 24) };
    var frame = base(width, height, pad);
    frame._scaleMax = maxValue;
    axes(frame, {
      xTicks: [],
      yTicks: options.yTicks || [0, 0.25, 0.5, 0.75, 1],
      yFormat: options.yFormat || function (v) {
        var value = v * maxValue;
        return options.valueFormat ? options.valueFormat(value) : (Number.isInteger(value) ? String(value) : value.toFixed(2));
      },
      yLabel: options.yLabel
    });
    var slot = frame.inner.w / labels.length;
    var barW = Math.min(52, slot * 0.6);
    labels.forEach(function (label, index) {
      var value = Number(values[index]) || 0;
      var xCenter = pad.left + slot * (index + 0.5);
      var barH = frame.inner.h * (value / maxValue);
      var color = options.colorFor ? options.colorFor(label, index) : PALETTE.purple;
      barPath(frame, xCenter - barW / 2, pad.top + frame.inner.h, xCenter + barW / 2, pad.top + frame.inner.h - barH, color);
      frame.svg.appendChild(text(xCenter, pad.top + frame.inner.h - barH - 4, (options.valueFormat ? options.valueFormat(value) : value.toFixed(3)), { "text-anchor": "middle" }));
      frame.svg.appendChild(text(xCenter, pad.top + frame.inner.h + 14, label, { "text-anchor": "middle", transform: "rotate(0)" }));
    });
    clear(container);
    container.appendChild(frame.svg);
  }

  /* ---------------------------------------------------------------- line -- */
  function line(container, options) {
    var series = (options.series || []).filter(function (s) { return s.points && s.points.length; });
    if (!series.length) return emptyNote(container, options.emptyMessage);
    var width = 520;
    var height = 300;
    var pad = { top: 14, right: 16, bottom: 46, left: 46 };
    var frame = base(width, height, pad);
    var pos = axes(frame, {
      xTicks: options.xTicks || [0, 0.25, 0.5, 0.75, 1],
      yTicks: options.yTicks || [0, 0.25, 0.5, 0.75, 1],
      xFormat: options.xFormat || function (v) { return v.toFixed(2); },
      yFormat: options.yFormat || function (v) { return v.toFixed(2); },
      xLabel: options.xLabel,
      yLabel: options.yLabel
    });
    if (options.diagonal) {
      frame.svg.appendChild(svgEl("line", {
        x1: pos.x0, y1: pos.y0, x2: pos.x0 + frame.inner.w, y2: pad.top,
        stroke: PALETTE.grid, "stroke-dasharray": "4 4", "stroke-width": 1
      }));
    }
    series.forEach(function (entry) {
      var d = entry.points.map(function (point, index) {
        var x = pos.x0 + frame.inner.w * Math.max(0, Math.min(1, point.x));
        var y = pos.y0 - frame.inner.h * Math.max(0, Math.min(1, point.y));
        return (index === 0 ? "M" : "L") + x.toFixed(2) + " " + y.toFixed(2);
      }).join(" ");
      frame.svg.appendChild(svgEl("path", {
        d: d,
        fill: "none",
        stroke: entry.color || PALETTE.accent,
        "stroke-width": 2,
        "stroke-linejoin": "round",
        "stroke-dasharray": entry.dashed ? "5 4" : "none"
      }));
    });
    if (options.marker) {
      var mx = pos.x0 + frame.inner.w * options.marker.x;
      var my = pos.y0 - frame.inner.h * options.marker.y;
      frame.svg.appendChild(svgEl("circle", { cx: mx, cy: my, r: 3.5, fill: PALETTE.cyan }));
    }
    clear(container);
    container.appendChild(frame.svg);
  }

  /* ------------------------------------------------------------- heatmap -- */
  function heatmap(container, options) {
    var matrix = options.matrix || [];
    if (!matrix.length) return emptyNote(container, options.emptyMessage);
    var rows = matrix.length;
    var cols = matrix[0].length;
    var size = 232;
    var pad = { top: 26, right: 16, bottom: 30, left: 62 };
    var frame = base(360, size, pad);
    var maxValue = 1;
    matrix.forEach(function (row) { row.forEach(function (v) { maxValue = Math.max(maxValue, Number(v) || 0); }); });
    var cellW = frame.inner.w / cols;
    var cellH = frame.inner.h / rows;
    boardLabels(frame, options, pad, cellW, cellH);
    matrix.forEach(function (row, r) {
      row.forEach(function (raw, c) {
        var value = Number(raw) || 0;
        var intensity = maxValue ? value / maxValue : 0;
        var color = options.colorFor ? options.colorFor(value, intensity) : "rgba(124, 58, 237, " + (0.12 + 0.78 * intensity).toFixed(3) + ")";
        var x = pad.left + c * cellW;
        var y = pad.top + r * cellH;
        frame.svg.appendChild(svgEl("rect", { x: x + 2, y: y + 2, width: cellW - 4, height: cellH - 4, rx: 6, fill: color, stroke: "rgba(72,91,124,0.2)" }));
        frame.svg.appendChild(text(x + cellW / 2, y + cellH / 2 + 4, String(value), {
          "text-anchor": "middle",
          "font-size": "13",
          "font-weight": "700",
          fill: intensity > 0.55 ? "#ffffff" : "#17233b"
        }));
      });
    });
    container._frame = frame;
    clear(container);
    container.appendChild(frame.svg);
  }

  function boardLabels(frame, options, pad, cellW, cellH) {
    (options.colLabels || []).forEach(function (label, c) {
      frame.svg.appendChild(text(pad.left + cellW * (c + 0.5), pad.top - 10, label, { "text-anchor": "middle", "font-size": "10" }));
    });
    (options.rowLabels || []).forEach(function (label, r) {
      frame.svg.appendChild(text(pad.left - 8, pad.top + cellH * (r + 0.5) + 3, label, { "text-anchor": "end", "font-size": "10" }));
    });
    if (options.xLabel) frame.svg.appendChild(text(pad.left + frame.inner.w / 2, pad.top + frame.inner.h + 22, options.xLabel, { "text-anchor": "middle", class: "axis-label" }));
  }

  window.ChainTraceCharts = {
    PALETTE: PALETTE,
    bars: bars,
    horizontalBars: horizontalBars,
    line: line,
    heatmap: heatmap,
    pie: pie,
    emptyNote: emptyNote
  };
})();
