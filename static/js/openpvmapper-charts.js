/* OpenPVMapper page charts: dating by first_seen year, validation tiers by power class, and the confidence curve.
   Data: 2027.01 default view (validated != False), computed from release/current/full_internal.parquet.
   Labels come from window.OPVM_CHARTS.t, so the same file serves the EN and FR pages. */
(function () {
    "use strict";

    // [year, installations, MWp]
    var DATING = [[2005, 3433, 27.0], [2006, 6277, 31.1], [2007, 5475, 29.1], [2008, 13244, 73.0], [2009, 35832, 191.8],
        [2010, 46585, 276.0], [2011, 57740, 386.7], [2012, 108490, 818.6], [2013, 64459, 684.4], [2014, 49242, 525.1],
        [2015, 66162, 636.8], [2016, 38747, 498.6], [2017, 26067, 338.1], [2018, 67859, 598.3], [2019, 30878, 443.8],
        [2020, 49819, 787.0], [2021, 63215, 773.8], [2022, 56955, 929.5], [2023, 87291, 957.2], [2024, 149664, 1373.7],
        [2025, 113893, 1937.0], [2026, 33265, 287.9]];
    // [year, installations by class (< 36, 36-100, 100-250, > 250 kWp), MWp by class (same order)]
    var DATING_PC = [[2005, 3363, 56, 12, 2, 17.8, 3.3, 1.8, 4.2], [2006, 6206, 58, 13, 0, 26.1, 3.3, 1.7, 0.0], [2007, 5411, 54, 9, 1, 24.0, 3.3, 1.4, 0.5], [2008, 13040, 168, 30, 6, 56.5, 9.5, 4.2, 2.8], [2009, 35341, 400, 74, 17, 145.4, 22.3, 10.4, 13.7], [2010, 45513, 880, 169, 23, 186.9, 48.3, 23.7, 17.1], [2011, 55773, 1538, 383, 46, 226.8, 87.8, 53.9, 18.2], [2012, 104220, 3093, 1027, 150, 415.7, 180.3, 151.5, 71.0], [2013, 60254, 2969, 1052, 184, 266.0, 182.3, 159.3, 76.7], [2014, 46193, 2124, 816, 109, 202.7, 138.2, 119.1, 65.0], [2015, 62838, 2301, 825, 198, 268.7, 145.5, 123.2, 99.5], [2016, 35585, 2236, 826, 100, 179.4, 150.1, 124.4, 44.7], [2017, 24197, 1329, 471, 70, 107.3, 93.4, 67.0, 70.4], [2018, 65024, 2003, 695, 137, 266.9, 131.9, 107.1, 92.4], [2019, 27826, 2344, 612, 96, 133.5, 164.2, 97.9, 48.2], [2020, 44453, 4049, 1101, 216, 204.7, 285.6, 171.6, 125.0], [2021, 58323, 3690, 994, 208, 232.9, 244.7, 150.9, 145.4], [2022, 49698, 5771, 1277, 209, 244.3, 381.6, 195.6, 108.0], [2023, 80509, 5383, 1218, 181, 309.1, 354.9, 185.8, 107.5], [2024, 141517, 5766, 2005, 376, 496.6, 361.4, 307.4, 208.3], [2025, 99819, 9547, 4056, 471, 502.1, 595.4, 630.8, 208.8], [2026, 31562, 1260, 380, 63, 123.8, 76.2, 55.9, 32.0]];
    var PC_COLORS = ["#a9cdf4", "#5c9ce6", "#1f6fcc", "#0d3f80"];
    // tier: [installations, MWp]; v = validated, c = corroborated (>= 2 sources), s = single source
    var TRUST = {
        P1: { v: [38610, 121.1], c: [426524, 1237.7], s: [678896, 1852.1] },
        P2: { v: [13377, 284.6], c: [23625, 457.7], s: [70534, 1246.6] },
        P3: { v: [14000, 931.5], c: [15406, 1006.8], s: [30372, 1889.7] },
        P4: { v: [5397, 834.6], c: [4933, 739.2], s: [8744, 1327.6] },
        P5: { v: [1167, 818.4], c: [672, 260.5], s: [1341, 680.2] },
        All: { v: [72551, 2990.3], c: [471160, 3701.9], s: [789887, 6996.3] }
    };
    var TIER_COLORS = { v: "#1c6dc9", c: "#9cc4ef", s: "#dfe3e8" };
    var BAR = "#257de0";
    var SVGNS = "http://www.w3.org/2000/svg";

    var T = (window.OPVM_CHARTS || {}).t;
    if (!T) return;
    var fmt = new Intl.NumberFormat(T.locale || "en-GB", { maximumFractionDigits: 0 });
    var tip = document.getElementById("chart-tip");

    function showTip(html, ev) {
        tip.innerHTML = html;
        tip.style.display = "block";
        var x = ev.clientX + 14, y = ev.clientY + 14;
        var w = tip.offsetWidth, h = tip.offsetHeight;
        if (x + w > window.innerWidth - 8) x = ev.clientX - w - 14;
        if (y + h > window.innerHeight - 8) y = ev.clientY - h - 14;
        tip.style.left = x + "px";
        tip.style.top = y + "px";
    }
    function hideTip() { tip.style.display = "none"; }

    function el(name, attrs, parent) {
        var e = document.createElementNS(SVGNS, name);
        for (var k in attrs) e.setAttribute(k, attrs[k]);
        if (parent) parent.appendChild(e);
        return e;
    }

    function niceMax(v) {
        var p = Math.pow(10, Math.floor(Math.log10(v))), m = v / p;
        var step = m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10;
        return step * p;
    }

    function wireSeg(card, attr, state, key, draw) {
        card.querySelectorAll("button[data-" + attr + "]").forEach(function (b) {
            b.addEventListener("click", function () {
                state[key] = b.getAttribute("data-" + attr);
                card.querySelectorAll("button[data-" + attr + "]").forEach(function (o) {
                    o.setAttribute("aria-pressed", o === b ? "true" : "false");
                });
                draw();
            });
        });
    }

    /* ---------- dating ---------- */
    function dating() {
        var card = document.getElementById("dating-chart");
        if (!card) return;
        var plot = card.querySelector("[data-role=plot]"), title = card.querySelector("[data-role=title]");
        var legend = card.querySelector("[data-role=legend]");
        var st = { metric: "mw", mode: "year", split: "all" };
        if (legend) {
            T.dating.pc.forEach(function (lab, k) {
                var it = document.createElement("span");
                it.innerHTML = '<i style="background:' + PC_COLORS[k] + '"></i>';
                it.appendChild(document.createTextNode(lab));
                legend.appendChild(it);
            });
        }

        function draw() {
            var idx = st.metric === "mw" ? 2 : 1, cum = st.mode === "cum", acc = 0, split = st.split === "pc";
            var vals = DATING.map(function (d) { acc += d[idx]; return cum ? acc : d[idx]; });
            // per-class values, [year][class], cumulated if needed
            var off = st.metric === "mw" ? 5 : 1, accs = [0, 0, 0, 0];
            var parts = DATING_PC.map(function (d) {
                return [0, 1, 2, 3].map(function (k) { accs[k] += d[off + k]; return cum ? accs[k] : d[off + k]; });
            });
            if (legend) legend.style.display = split ? "" : "none";
            title.textContent = T.dating[st.metric + (cum ? "c" : "")];
            plot.innerHTML = "";
            var W = Math.max(300, plot.clientWidth), H = W < 520 ? 230 : 280;
            var m = { l: W < 520 ? 44 : 56, r: 8, t: 10, b: 26 };
            var iw = W - m.l - m.r, ih = H - m.t - m.b;
            var ymax = niceMax(Math.max.apply(null, vals));
            var svg = el("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img",
                "aria-label": title.textContent });
            plot.appendChild(svg);
            for (var i = 0; i <= 4; i++) {
                var gv = ymax * i / 4, gy = m.t + ih - ih * i / 4;
                el("line", { x1: m.l, x2: W - m.r, y1: gy, y2: gy, stroke: i ? "#edf0f2" : "#adb5bd", "stroke-width": 1 }, svg);
                var tx = el("text", { x: m.l - 6, y: gy + 4, "text-anchor": "end", class: "ax" }, svg);
                tx.textContent = gv >= 1e6 ? (gv / 1e6) + " M" : gv >= 1e4 ? fmt.format(gv / 1e3) + " k" : fmt.format(gv);
            }
            var n = vals.length, slot = iw / n, bw = Math.max(4, slot - 2);
            var every = slot >= 34 ? 1 : slot >= 17 ? 2 : 5;
            vals.forEach(function (v, i) {
                var x = m.l + i * slot + (slot - bw) / 2, h = ih * v / ymax, y = m.t + ih - h;
                var r = Math.min(4, bw / 2, h);
                var d = "M" + x + "," + (m.t + ih) + " V" + (y + r) + " Q" + x + "," + y + " " + (x + r) + "," + y +
                    " H" + (x + bw - r) + " Q" + (x + bw) + "," + y + " " + (x + bw) + "," + (y + r) + " V" + (m.t + ih) + " Z";
                var year = DATING[i][0], partial = year === 2026;
                if (!split) el("path", { d: d, fill: BAR, "fill-opacity": partial ? 0.4 : 1 }, svg);
                else {
                    var base = m.t + ih, top = -1;
                    parts[i].forEach(function (pv, k) { if (pv > 0) top = k; });
                    parts[i].forEach(function (pv, k) {
                        var sh = ih * pv / ymax;
                        if (sh <= 0) return;
                        var sy = base - sh, gap = k < top && sh > 3 ? 2 : 0;
                        if (k === top) {
                            var rr = Math.min(4, bw / 2, sh);
                            el("path", { d: "M" + x + "," + base + " V" + (sy + rr) + " Q" + x + "," + sy + " " + (x + rr) + "," + sy +
                                " H" + (x + bw - rr) + " Q" + (x + bw) + "," + sy + " " + (x + bw) + "," + (sy + rr) + " V" + base + " Z",
                                fill: PC_COLORS[k], "fill-opacity": partial ? 0.45 : 1 }, svg);
                        } else {
                            el("rect", { x: x, y: sy + gap, width: bw, height: Math.max(0, sh - gap), fill: PC_COLORS[k],
                                "fill-opacity": partial ? 0.45 : 1 }, svg);
                        }
                        base = sy;
                    });
                }
                if (i % every === 0) {
                    var lt = el("text", { x: m.l + i * slot + slot / 2, y: H - 8, "text-anchor": "middle", class: "ax" }, svg);
                    lt.textContent = every === 1 ? year : "’" + String(year).slice(2);
                }
                var hit = el("rect", { x: m.l + i * slot, y: m.t, width: slot, height: ih, fill: "transparent" }, svg);
                function over(ev) {
                    var row = DATING[i];
                    var html = "<b>" + year + (partial ? " (" + T.partial + ")" : "") + "</b><br>";
                    var unit = st.metric === "mw" ? " " + T.unitMW : " " + T.inst;
                    if (split) {
                        for (var k = 3; k >= 0; k--) {
                            html += '<span style="display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px;background:' +
                                PC_COLORS[k] + '"></span>' + T.dating.pc[k] + ": " + fmt.format(parts[i][k]) + unit + "<br>";
                        }
                        html += T.dating.total + ": " + fmt.format(v) + unit;
                    }
                    else if (cum) html += fmt.format(v) + unit;
                    else html += fmt.format(row[2]) + " " + T.unitMW + "<br>" + fmt.format(row[1]) + " " + T.inst;
                    showTip(html, ev);
                }
                hit.addEventListener("mousemove", over);
                hit.addEventListener("mouseleave", hideTip);
                hit.addEventListener("touchstart", function (ev) { over(ev.touches[0]); }, { passive: true });
            });
        }
        wireSeg(card, "metric", st, "metric", draw);
        wireSeg(card, "mode", st, "mode", draw);
        wireSeg(card, "split", st, "split", draw);
        draw();
        var last = plot.clientWidth;
        window.addEventListener("resize", function () { if (plot.clientWidth !== last) { last = plot.clientWidth; draw(); } });
    }

    /* ---------- validation tiers ---------- */
    function trust() {
        var card = document.getElementById("trust-chart");
        if (!card) return;
        var plot = card.querySelector("[data-role=plot]"), title = card.querySelector("[data-role=title]");
        var st = { metric: "mw" };
        var keys = ["v", "c", "s"];

        function draw() {
            var idx = st.metric === "mw" ? 1 : 0;
            title.textContent = T.trust[st.metric];
            plot.innerHTML = "";
            ["P1", "P2", "P3", "P4", "P5", "All"].forEach(function (pc) {
                var d = TRUST[pc], tot = keys.reduce(function (a, k) { return a + d[k][idx]; }, 0);
                var row = document.createElement("div");
                row.className = "trust-row" + (pc === "All" ? " total" : "");
                var lab = document.createElement("span");
                lab.className = "lab";
                lab.textContent = pc === "All" ? T.all : T.classes[pc];
                row.appendChild(lab);
                var bar = document.createElement("div");
                bar.className = "trust-bar";
                keys.forEach(function (k, j) {
                    var share = d[k][idx] / tot * 100;
                    var seg = document.createElement("div");
                    seg.className = "seg-" + k;
                    seg.style.width = share + "%";
                    seg.style.background = TIER_COLORS[k];
                    if (share >= 6) seg.innerHTML = "<span>" + Math.round(share) + "%</span>";
                    var html = "<b>" + lab.textContent + " · " + T.tiers[j] + "</b><br>" + Math.round(share) + "%<br>" +
                        fmt.format(d[k][1]) + " " + T.unitMW + " · " + fmt.format(d[k][0]) + " " + T.inst;
                    seg.addEventListener("mousemove", function (ev) { showTip(html, ev); });
                    seg.addEventListener("mouseleave", hideTip);
                    seg.addEventListener("touchstart", function (ev) { showTip(html, ev.touches[0]); }, { passive: true });
                    bar.appendChild(seg);
                });
                row.appendChild(bar);
                var tt = document.createElement("span");
                tt.className = "tot";
                tt.textContent = st.metric === "mw" ? (tot / 1000).toFixed(1).replace(".", T.locale === "fr-FR" ? "," : ".") + " GWp" : fmt.format(tot);
                row.appendChild(tt);
                plot.appendChild(row);
            });
            // drop in-bar labels that do not fit
            plot.querySelectorAll(".trust-bar > div").forEach(function (seg) {
                var sp = seg.firstChild; if (sp && sp.offsetWidth + 6 > seg.clientWidth) seg.textContent = "";
            });
        }
        wireSeg(card, "metric", st, "metric", draw);
        draw();
    }

    /* ---------- confidence curve ---------- */
    // Index i = minimum confidence i / 100 (rows with confidence >= i/100, default view).
    // Each entry: [% of installations kept, % of capacity kept, expected precision of installations kept (%),
    //              expected precision weighted by capacity (%)]. Expected precision = mean confidence of the kept rows
    // (the score is calibrated). Index 100 = validated rows only. Totals: 1,333,544 installations, 13,688 MWp.
    var CONF_TOT = { n: 1333544, mw: 13688 };
    var CONF = [[100,100,76,86.7],[100,100,76,86.7],[100,100,76,86.8],[100,100,76,86.8],[100,100,76,86.8],[100,100,76,86.8],[100,100,76,86.8],[100,100,76,86.8],[100,100,76,86.8],[100,100,76,86.8],[96.2,97.7,78.7,88.5],[90.4,94.9,83.1,90.9],[90.4,94.9,83.1,90.9],[90.4,94.9,83.1,90.9],[90.4,94.9,83.1,90.9],[90.4,94.9,83.1,90.9],[90.4,94.9,83.1,90.9],[90.4,94.9,83.1,90.9],[90.4,94.9,83.1,90.9],[90.4,94.9,83.1,90.9],[90.4,94.9,83.1,90.9],[89.3,94.4,83.8,91.3],[89.3,94.4,83.9,91.3],[89.3,94.4,83.9,91.3],[89.2,94.4,83.9,91.3],[89.2,94.3,83.9,91.3],[89.2,94.3,83.9,91.3],[89.2,94.3,83.9,91.3],[89.2,94.3,83.9,91.3],[89.2,94.3,83.9,91.3],[89.1,94.3,84,91.3],[86,92.9,85.9,92.3],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[85.7,92.7,86.1,92.4],[84.1,92,86.9,92.8],[84.1,92,86.9,92.8],[84.1,92,86.9,92.8],[84.1,92,87,92.8],[84.1,92,87,92.8],[84,92,87,92.8],[84,91.9,87,92.8],[84,91.9,87,92.8],[82.5,91.2,87.7,93.1],[82.4,91.2,87.7,93.1],[82.4,91.2,87.7,93.1],[82.4,91.2,87.7,93.2],[82.3,91.2,87.7,93.2],[82.2,91.1,87.8,93.2],[82.2,91.1,87.8,93.2],[82.2,91.1,87.8,93.2],[82.2,91.1,87.8,93.2],[75.7,88,90.2,94.3],[69.8,85,92.6,95.5],[69.8,85,92.6,95.5],[69.8,85,92.6,95.5],[69.8,85,92.6,95.5],[69.7,85,92.6,95.5],[69.7,85,92.6,95.5],[69.7,85,92.6,95.5],[69.7,85,92.6,95.5],[69.7,85,92.6,95.5],[69.7,85,92.6,95.5],[65.5,82.7,94,96.2],[65.5,82.7,94,96.2],[65.5,82.7,94,96.2],[65.5,82.7,94,96.2],[65.5,82.7,94,96.2],[65.5,82.7,94,96.2],[65.5,82.7,94,96.2],[65.5,82.7,94,96.2],[65.5,82.7,94,96.2],[65.5,82.7,94,96.2],[65.5,82.7,94,96.2],[64.3,82,94.3,96.3],[64.1,81.9,94.3,96.3],[61.8,80.6,94.7,96.5],[61.8,80.5,94.7,96.6],[61.8,80.5,94.7,96.6],[61.7,80.5,94.7,96.6],[55.4,76.7,95.4,97],[55.4,76.6,95.5,97],[48.4,71.8,96.2,97.5],[48.4,71.7,96.2,97.5],[48.4,71.7,96.2,97.5],[31.5,56.7,98,98.7],[26.8,51.8,98.7,99.1],[26.8,51.8,98.7,99.1],[26.8,51.8,98.7,99.1],[25.3,50.1,98.8,99.2],[13.9,36.6,99.4,99.6],[5.4,21.9,100,100]];
    var CONF_KEPT = "#257de0", CONF_PREC = "#2b8a3e";

    function confidence() {
        var card = document.getElementById("conf-chart");
        if (!card) return;
        var C = T.conf;
        var plot = card.querySelector("[data-role=plot]"), title = card.querySelector("[data-role=title]");
        var read = card.querySelector("[data-role=readout]"), slider = card.querySelector("input[type=range]");
        var lgKept = card.querySelector("[data-role=lg-kept]"), lgPrec = card.querySelector("[data-role=lg-prec]");
        var st = { metric: "mw", i: 90 };
        var H = 250, M = { l: 40, r: 14, t: 12, b: 32 };
        var parts = {};

        function pct(v) { return v.toFixed(0).replace(".", T.locale === "fr-FR" ? "," : "."); }
        function num(v) { return fmt.format(v); }

        function update() {
            var mw = st.metric === "mw", row = CONF[st.i];
            var kept = mw ? row[1] : row[0], prec = mw ? row[3] : row[2];
            var abs = mw ? C.gwp(CONF_TOT.mw * kept / 100000) : num(CONF_TOT.n * kept / 100) + " " + T.inst;
            var th = (st.i / 100).toFixed(2).replace(".", T.locale === "fr-FR" ? "," : ".");
            read.innerHTML = C.read.replace("{th}", "<b>" + th + "</b>").replace("{kept}", "<b>" + pct(kept) + "%</b>")
                .replace("{abs}", abs).replace("{prec}", "<b>" + pct(prec) + "%</b>").replace("{what}", mw ? C.whatMw : C.whatN);
            slider.value = st.i;
            if (parts.guide) {
                var x = parts.x(st.i);
                parts.guide.setAttribute("x1", x); parts.guide.setAttribute("x2", x);
                parts.d1.setAttribute("cx", x); parts.d1.setAttribute("cy", parts.y(kept));
                parts.d2.setAttribute("cx", x); parts.d2.setAttribute("cy", parts.y(prec));
            }
        }

        function draw() {
            var mw = st.metric === "mw", ki = mw ? 1 : 0, pi = mw ? 3 : 2;
            title.textContent = C.title[st.metric];
            lgKept.textContent = C.kept[st.metric]; lgPrec.textContent = C.prec;
            plot.innerHTML = "";
            var w = plot.clientWidth || 640, iw = w - M.l - M.r, ih = H - M.t - M.b;
            var svg = el("svg", { width: w, height: H, viewBox: "0 0 " + w + " " + H, role: "img", "aria-label": C.aria }, plot);
            var x = function (i) { return M.l + iw * i / 100; };
            var y = function (p) { return M.t + ih * (1 - p / 100); };
            parts.x = x; parts.y = y;
            [0, 25, 50, 75, 100].forEach(function (g) {
                el("line", { x1: M.l, x2: M.l + iw, y1: y(g), y2: y(g), stroke: "#e9ecef" }, svg);
                var t = el("text", { x: M.l - 6, y: y(g) + 4, "text-anchor": "end", "class": "ax" }, svg); t.textContent = g + "%";
            });
            [0, 20, 40, 60, 80, 100].forEach(function (g) {
                var t = el("text", { x: x(g), y: H - 12, "text-anchor": "middle", "class": "ax" }, svg);
                t.textContent = (g / 100).toFixed(1).replace(".", T.locale === "fr-FR" ? "," : ".");
            });
            var tx = el("text", { x: M.l + iw / 2, y: H - 0.5, "text-anchor": "middle", "class": "ax" }, svg); tx.textContent = C.xlabel;
            function line(idx, color, dash) {
                var d = "";
                for (var i = 0; i < CONF.length; i++) d += (i ? "L" : "M") + x(i).toFixed(1) + "," + y(CONF[i][idx]).toFixed(1);
                el("path", { d: d, fill: "none", stroke: color, "stroke-width": 2.4, "stroke-dasharray": dash || "" }, svg);
            }
            line(ki, CONF_KEPT); line(pi, CONF_PREC, "6 4");
            parts.guide = el("line", { y1: M.t, y2: M.t + ih, stroke: "#495057", "stroke-width": 1, "stroke-dasharray": "2 3" }, svg);
            parts.d1 = el("circle", { r: 5, fill: CONF_KEPT, stroke: "#fff", "stroke-width": 2 }, svg);
            parts.d2 = el("circle", { r: 5, fill: CONF_PREC, stroke: "#fff", "stroke-width": 2 }, svg);
            var hit = el("rect", { x: M.l, y: M.t, width: iw, height: ih, fill: "transparent", style: "cursor:crosshair" }, svg);
            function move(ev) {
                var r = svg.getBoundingClientRect();
                st.i = Math.max(0, Math.min(100, Math.round((ev.clientX - r.left - M.l) / iw * 100)));
                update();
            }
            hit.addEventListener("mousemove", move);
            hit.addEventListener("click", move);
            hit.addEventListener("touchstart", function (ev) { move(ev.touches[0]); }, { passive: true });
            hit.addEventListener("touchmove", function (ev) { move(ev.touches[0]); }, { passive: true });
            update();
        }
        slider.addEventListener("input", function () { st.i = parseInt(slider.value, 10); update(); });
        card.querySelectorAll("button[data-preset]").forEach(function (b) {
            b.addEventListener("click", function () { st.i = Math.round(parseFloat(b.getAttribute("data-preset")) * 100); update(); });
        });
        wireSeg(card, "metric", st, "metric", draw);
        var last = 0;
        window.addEventListener("resize", function () { if (plot.clientWidth !== last) { last = plot.clientWidth; draw(); } });
        last = plot.clientWidth;
        draw();
    }

    document.addEventListener("touchstart", function (ev) {
        if (!ev.target.closest || !ev.target.closest(".chart-card")) hideTip();
    }, { passive: true });

    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", function () { dating(); trust(); confidence(); });
    else { dating(); trust(); confidence(); }
})();
