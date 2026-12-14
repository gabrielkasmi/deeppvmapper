/* OpenPVMapper page: orientation charts (azimuth rose, tilt histogram, map by département).
   Data: 2027.01 default view, LiDAR measurements only (tilt_method / azimuth_method = 'lidar').
   Labels come from window.OPVM_CHARTS.t.orient. */
(function () {
    "use strict";

    // azimuth, 24 sectors of 15° centred on 0°, 15°, ... : [installations, MWp]
    var ROSE = {
        small: [[8957, 52.9], [9388, 52.5], [12303, 66.8], [14345, 76.9], [13083, 65.3], [16087, 76.3], [24936, 106.1], [36008, 140.1], [52088, 194.0], [69680, 266.6], [85200, 323.8], [102600, 390.4], [120249, 481.6], [113674, 439.5], [99643, 382.9], [75467, 291.7], [53147, 202.6], [39363, 154.0], [32316, 131.3], [21234, 94.0], [14947, 73.1], [15141, 76.3], [12521, 63.5], [10247, 54.1]],
        large: [[808, 66.7], [604, 53.8], [618, 51.2], [591, 50.2], [673, 63.4], [913, 80.7], [1206, 105.4], [1413, 122.5], [1935, 180.9], [2885, 251.8], [4242, 432.4], [5890, 578.8], [14806, 1557.0], [6908, 688.4], [4542, 478.5], [2732, 246.0], [1732, 156.5], [1320, 123.4], [1289, 113.1], [1119, 103.3], [887, 78.0], [765, 67.5], [611, 51.7], [621, 53.9]]
    };
    // tilt, 2° bins from 0° (last bin = 60° and more): [installations, MWp]
    var HIST = {
        small: [[51539, 362.7], [25692, 137.4], [28372, 172.1], [26065, 136.0], [27300, 162.6], [31558, 215.0], [39881, 249.3], [78706, 456.3], [156652, 602.2], [163482, 561.5], [90665, 325.2], [55471, 197.5], [44114, 160.4], [36078, 126.5], [31168, 106.2], [31422, 104.0], [25820, 82.6], [35438, 113.8], [23670, 77.4], [28446, 95.1], [24358, 81.9], [22470, 75.3], [33136, 107.8], [12138, 39.8], [7069, 24.9], [4573, 17.9], [2474, 9.1], [1716, 6.3], [1318, 4.9], [1216, 4.9]],
        large: [[10640, 1398.1], [2645, 295.9], [3831, 448.5], [2033, 215.0], [3572, 437.8], [6571, 759.8], [6288, 572.1], [14785, 1344.3], [12127, 1081.0], [5609, 535.8], [2274, 211.4], [805, 79.1], [826, 87.1], [459, 41.1], [264, 22.0], [220, 19.1], [93, 5.9], [98, 7.3], [49, 2.6], [42, 2.5], [38, 2.4], [40, 1.8], [37, 2.2], [11, 0.6], [9, 0.4], [4, 0.3], [2, 0.1], [2, 0.1], [4, 0.2], [7, 0.4]]
    };
    var BAR = "#257de0";
    // sequential blue ramp, light to dark
    var RAMP = ["#e3eefb", "#bcd6f5", "#8dbaee", "#5b9ae4", "#2f78cf", "#1a56a0"];
    // map variables: index in the per-département array [median tilt, % flat, % south, % LiDAR coverage]
    var BREAKS = { 0: [15, 20, 25, 30, 35], 1: [5, 7.5, 10, 15, 25], 2: [45, 50, 55, 60, 65] };
    var SVGNS = "http://www.w3.org/2000/svg";

    var C = window.OPVM_CHARTS || {}, T = C.t, O = T && T.orient;
    if (!O) return;
    var loc = T.locale || "en-GB";
    var fmt0 = new Intl.NumberFormat(loc, { maximumFractionDigits: 0 });
    var fmt1 = new Intl.NumberFormat(loc, { maximumFractionDigits: 1, minimumFractionDigits: 1 });
    var tip = document.getElementById("chart-tip");

    function showTip(html, ev) {
        tip.innerHTML = html;
        tip.style.display = "block";
        var x = ev.clientX + 14, y = ev.clientY + 14, w = tip.offsetWidth, h = tip.offsetHeight;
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
    function hover(node, html) {
        node.addEventListener("mousemove", function (ev) { showTip(html, ev); });
        node.addEventListener("mouseleave", hideTip);
        node.addEventListener("touchstart", function (ev) { showTip(html, ev.touches[0]); }, { passive: true });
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
    function pct(v) { return fmt1.format(v) + "%"; }

    /* ---------- rose + histogram ---------- */
    function orient() {
        var card = document.getElementById("orient-chart");
        if (!card) return;
        var st = { metric: "mw", seg: "small" };
        var roseEl = card.querySelector("[data-role=rose]"), histEl = card.querySelector("[data-role=hist]");

        function draw() {
            var idx = st.metric === "mw" ? 1 : 0;
            card.querySelector("[data-role=rose-title]").textContent = O["rose_" + st.metric];
            card.querySelector("[data-role=hist-title]").textContent = O["hist_" + st.metric];

            // rose
            var rose = ROSE[st.seg], tot = rose.reduce(function (a, r) { return a + r[idx]; }, 0);
            var shares = rose.map(function (r) { return r[idx] / tot * 100; });
            var smax = Math.max.apply(null, shares);
            roseEl.innerHTML = "";
            var S = Math.min(300, Math.max(220, roseEl.clientWidth)), c = S / 2, R = c - 26;
            var svg = el("svg", { width: S, height: S, viewBox: "0 0 " + S + " " + S, role: "img", "aria-label": O["rose_" + st.metric] }, roseEl);
            [0.25, 0.5, 0.75, 1].forEach(function (f) {
                el("circle", { cx: c, cy: c, r: R * Math.sqrt(f), fill: "none", stroke: "#edf0f2" }, svg);
            });
            el("line", { x1: c, y1: c - R, x2: c, y2: c + R, stroke: "#edf0f2" }, svg);
            el("line", { x1: c - R, y1: c, x2: c + R, y2: c, stroke: "#edf0f2" }, svg);
            [[T.orient.compass ? T.orient.compass[0] : "N", 0], [T.orient.compass ? T.orient.compass[1] : "E", 90], [T.orient.compass ? T.orient.compass[2] : "S", 180], [T.orient.compass ? T.orient.compass[3] : "W", 270]].forEach(function (d) {
                var a = d[1] * Math.PI / 180;
                var t = el("text", { x: c + Math.sin(a) * (R + 14), y: c - Math.cos(a) * (R + 14) + 4, "text-anchor": "middle", class: "ax cardinal" }, svg);
                t.textContent = d[0];
            });
            shares.forEach(function (v, i) {
                var r = R * Math.sqrt(v / smax);
                var a0 = (i * 15 - 7.5 + 0.8) * Math.PI / 180, a1 = (i * 15 + 7.5 - 0.8) * Math.PI / 180;
                var d = "M" + c + "," + c + " L" + (c + Math.sin(a0) * r) + "," + (c - Math.cos(a0) * r) +
                    " A" + r + "," + r + " 0 0 1 " + (c + Math.sin(a1) * r) + "," + (c - Math.cos(a1) * r) + " Z";
                var w = el("path", { d: d, fill: BAR, "fill-opacity": 0.9 }, svg);
                var deg = i * 15;
                var name = deg === 180 ? " (" + O.south + ")" : deg === 0 ? " (" + O.north + ")" : deg === 90 ? " (" + O.east + ")" : deg === 270 ? " (" + O.west + ")" : "";
                hover(w, "<b>" + deg + "°" + name + " ± 7.5°</b><br>" + pct(v) + " " + O.of + " " +
                    (st.metric === "mw" ? T.unitMW : T.inst) + "<br>" + fmt0.format(rose[i][1]) + " " + T.unitMW + " · " + fmt0.format(rose[i][0]) + " " + T.inst);
            });

            // histogram
            var hist = HIST[st.seg], htot = hist.reduce(function (a, r) { return a + r[idx]; }, 0);
            var hs = hist.map(function (r) { return r[idx] / htot * 100; });
            histEl.innerHTML = "";
            var W = Math.max(260, histEl.clientWidth), H = 260, m = { l: 36, r: 6, t: 8, b: 26 };
            var iw = W - m.l - m.r, ih = H - m.t - m.b, hmax = Math.ceil(Math.max.apply(null, hs) / 5) * 5;
            var hsvg = el("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": O["hist_" + st.metric] }, histEl);
            for (var g = 0; g <= hmax; g += hmax > 20 ? 10 : 5) {
                var gy = m.t + ih - ih * g / hmax;
                el("line", { x1: m.l, x2: W - m.r, y1: gy, y2: gy, stroke: g ? "#edf0f2" : "#adb5bd" }, hsvg);
                el("text", { x: m.l - 6, y: gy + 4, "text-anchor": "end", class: "ax" }, hsvg).textContent = g + "%";
            }
            var slot = iw / hs.length, bw = Math.max(2, slot - 2);
            hs.forEach(function (v, i) {
                var h = ih * v / hmax, x = m.l + i * slot + (slot - bw) / 2, y = m.t + ih - h, r = Math.min(3, bw / 2, h);
                el("path", { d: "M" + x + "," + (m.t + ih) + " V" + (y + r) + " Q" + x + "," + y + " " + (x + r) + "," + y +
                    " H" + (x + bw - r) + " Q" + (x + bw) + "," + y + " " + (x + bw) + "," + (y + r) + " V" + (m.t + ih) + " Z", fill: BAR }, hsvg);
                if (i % 5 === 0) el("text", { x: m.l + i * slot, y: H - 8, "text-anchor": "middle", class: "ax" }, hsvg).textContent = (i * 2) + "°";
                var hit = el("rect", { x: m.l + i * slot, y: m.t, width: slot, height: ih, fill: "transparent" }, hsvg);
                var lab = i === hs.length - 1 ? "≥ " + (i * 2) + "°" : (i * 2) + "–" + (i * 2 + 2) + "°";
                hover(hit, "<b>" + lab + "</b><br>" + pct(v) + "<br>" + fmt0.format(hist[i][1]) + " " + T.unitMW + " · " + fmt0.format(hist[i][0]) + " " + T.inst);
            });
            el("text", { x: m.l + iw, y: H - 8, "text-anchor": "end", class: "ax" }, hsvg).textContent = "60°";
        }
        wireSeg(card, "metric", st, "metric", draw);
        wireSeg(card, "seg", st, "seg", draw);
        draw();
        var last = histEl.clientWidth;
        window.addEventListener("resize", function () { if (histEl.clientWidth !== last) { last = histEl.clientWidth; draw(); } });
    }

    /* ---------- map by département ---------- */
    function omap() {
        var card = document.getElementById("orient-map");
        if (!card) return;
        var mapEl = card.querySelector("[data-role=map]"), legEl = card.querySelector("[data-role=legend]");
        var st = { v: "0" }, data = null, paths = {};

        function color(v, br) {
            for (var i = 0; i < br.length; i++) if (v < br[i]) return RAMP[i];
            return RAMP[br.length];
        }
        function build() {
            var svg = el("svg", { viewBox: "0 0 " + data.w + " " + data.h, role: "img", class: "omap-svg" }, mapEl);
            var defs = el("defs", {}, svg);
            var pat = el("pattern", { id: "omap-hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
            el("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: "#fff", "stroke-width": 2.2, "stroke-opacity": 0.85 }, pat);
            Object.keys(data.p).forEach(function (code) {
                var g = el("g", {}, svg);
                var p = el("path", { d: data.p[code][1], stroke: "#fff", "stroke-width": 0.8 }, g);
                var v = data.v[code];
                if (v && v[3] < 60) el("path", { d: data.p[code][1], fill: "url(#omap-hatch)", "pointer-events": "none" }, g);
                paths[code] = p;
                function over(ev) {
                    var val = v ? v[+st.v] : null;
                    showTip("<b>" + data.p[code][0] + " (" + code + ")</b><br>" + (val == null ? "–" :
                        (st.v === "0" ? fmt1.format(val) + "°" : pct(val))) + "<br>" + O.cov + " " + (v ? pct(v[3]) : "–"), ev);
                    p.setAttribute("stroke", "#2c3e50"); p.setAttribute("stroke-width", 1.6); g.parentNode.appendChild(g);
                }
                p.addEventListener("mousemove", over);
                p.addEventListener("mouseleave", function () { hideTip(); p.setAttribute("stroke", "#fff"); p.setAttribute("stroke-width", 0.8); });
                p.addEventListener("touchstart", function (ev) { over(ev.touches[0]); }, { passive: true });
            });
        }
        function draw() {
            var k = +st.v, br = BREAKS[k];
            card.querySelector("[data-role=title]").textContent = O.vars[k];
            Object.keys(paths).forEach(function (code) {
                var v = data.v[code];
                paths[code].setAttribute("fill", v ? color(v[k], br) : "#f1f3f5");
            });
            var unit = k === 0 ? "°" : "%";
            var html = "";
            for (var i = RAMP.length - 1; i >= 0; i--) {
                var lab = i === 0 ? "< " + br[0] + unit : i === RAMP.length - 1 ? "≥ " + br[i - 1] + unit : br[i - 1] + "–" + br[i] + unit;
                html += "<div><i style=\"background:" + RAMP[i] + "\"></i>" + lab + "</div>";
            }
            html += "<div class=\"hatch\"><i></i>" + O.cov + " &lt; 60%</div>";
            legEl.innerHTML = html;
        }
        wireSeg(card, "var", st, "v", function () { if (data) draw(); });
        fetch(((window.OPVM_CHARTS || {}).base || "../") + "static/data/stats/opvm_orientation_map.json").then(function (r) { return r.json(); }).then(function (j) {
            data = j; build(); draw();
        }).catch(function () { mapEl.textContent = ""; });
    }

    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", function () { orient(); omap(); });
    else { orient(); omap(); }
})();
