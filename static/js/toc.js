/* Floating table of contents for long pages (opt-in with `toc: true` in the front matter).
   Collects h2 and h3.sub / h3.subsection of the page sections, shows the sub-headings of the
   section being read only, highlights the current heading, folds on small screens.
   Strings: English / French from <html lang>. */
(function () {
    "use strict";
    var FR = document.documentElement.lang === "fr";
    var LABEL = FR ? "Sur cette page" : "On this page";
    var STORE = "dpm_toc";

    var heads = [];
    var used = {};
    function slug(t) {
        var s = t.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "")
            .replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "section";
        var base = s, n = 2;
        while (used[s] || document.getElementById(s)) s = base + "-" + (n++);
        return s;
    }
    function label(h) {
        var c = h.cloneNode(true);
        var n = c.querySelector(".section-number");
        if (n) n.textContent = n.textContent.trim() + " ";
        return c.textContent.replace(/\s+/g, " ").trim();
    }
    var skip = ".share-box, .chart-card, .hub-card, .legacy-card, .modal, [role=dialog], footer, header, nav";
    document.querySelectorAll("body > section h2, body > section h3.sub, body > section h3.subsection").forEach(function (h) {
        if (h.closest(skip) || !h.getClientRects().length) return;
        var text = label(h);
        if (!text) return;
        if (!h.id) h.id = slug(text);
        used[h.id] = true;
        h.classList.add("toc-target");
        heads.push({ el: h, id: h.id, text: text, level: h.tagName === "H2" ? 1 : 2 });
    });
    if (heads.filter(function (x) { return x.level === 1; }).length < 2) return;

    // ---- build the DOM ----
    var nav = document.createElement("nav");
    nav.className = "page-toc";
    nav.setAttribute("aria-label", LABEL);
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "page-toc-toggle";
    btn.setAttribute("aria-expanded", "false");
    btn.innerHTML = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M2 4h12M2 8h12M2 12h8"/></svg><span></span>';
    btn.lastChild.textContent = LABEL;
    var panel = document.createElement("div");
    panel.className = "page-toc-panel";
    var root = document.createElement("ol");
    panel.appendChild(root);
    nav.appendChild(btn);
    nav.appendChild(panel);

    var links = {}, groups = [], cur = null;
    heads.forEach(function (x) {
        var a = document.createElement("a");
        a.href = "#" + x.id;
        a.textContent = x.text;
        links[x.id] = a;
        if (x.level === 1) {
            var li = document.createElement("li");
            li.className = "l1";
            li.appendChild(a);
            root.appendChild(li);
            cur = { li: li, sub: null, id: x.id };
            groups.push(cur);
        } else {
            if (!cur) {   // h3 before any h2: promote to top level
                var li0 = document.createElement("li"); li0.className = "l1"; li0.appendChild(a); root.appendChild(li0);
                return;
            }
            if (!cur.sub) { cur.sub = document.createElement("ol"); cur.sub.className = "l2"; cur.li.appendChild(cur.sub); }
            var li2 = document.createElement("li");
            li2.appendChild(a);
            cur.sub.appendChild(li2);
        }
        x.group = cur;
    });
    document.body.appendChild(nav);

    // ---- open / close ----
    var docked = function () { return window.innerWidth >= 1700; };
    function setOpen(o, remember) {
        nav.classList.toggle("is-open", o);
        btn.setAttribute("aria-expanded", o ? "true" : "false");
        if (remember) { try { localStorage.setItem(STORE, o ? "open" : "closed"); } catch (e) {} }
    }
    var saved = null;
    try { saved = localStorage.getItem(STORE); } catch (e) {}
    setOpen(saved ? (saved === "open" && docked()) : docked(), false);
    btn.addEventListener("click", function () { setOpen(!nav.classList.contains("is-open"), true); });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape" && nav.classList.contains("is-open") && !docked()) setOpen(false, false); });
    root.addEventListener("click", function (e) {
        if (e.target.closest("a") && !docked()) setOpen(false, false);
    });
    document.addEventListener("click", function (e) {
        if (!docked() && nav.classList.contains("is-open") && !nav.contains(e.target)) setOpen(false, false);
    });

    // ---- scroll spy + show after the header ----
    var hdr = document.querySelector("header");
    var ticking = false, lastId = null;
    function spy() {
        ticking = false;
        var past = hdr ? hdr.getBoundingClientRect().bottom < 40 : window.scrollY > 200;
        nav.classList.toggle("is-visible", past);
        var active = heads[0];
        for (var i = 0; i < heads.length; i++) {
            if (heads[i].el.getBoundingClientRect().top <= 140) active = heads[i]; else break;
        }
        if (!past) active = null;
        var id = active ? active.id : null;
        if (id === lastId) return;
        lastId = id;
        nav.querySelectorAll("a.is-active").forEach(function (a) { a.classList.remove("is-active"); });
        groups.forEach(function (g) { g.li.classList.remove("is-current"); });
        if (!active) return;
        links[id].classList.add("is-active");
        if (active.group) {
            active.group.li.classList.add("is-current");
            if (active.level === 2) active.group.li.firstChild.classList.add("is-active");
        }
        // keep the active link visible inside the panel (without moving the page)
        var a = links[id], pr = panel.getBoundingClientRect(), ar = a.getBoundingClientRect();
        if (ar.top < pr.top + 8) panel.scrollTop -= (pr.top + 8 - ar.top);
        else if (ar.bottom > pr.bottom - 8) panel.scrollTop += (ar.bottom - pr.bottom + 8);
    }
    function onScroll() { if (!ticking) { ticking = true; requestAnimationFrame(spy); } }
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    spy();
})();
