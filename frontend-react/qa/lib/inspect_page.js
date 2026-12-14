// In-page inspector used by qa/release_qa.mjs (injected with Page.addScriptToEvaluateOnNewDocument). Read-only: it never changes the page.
// window.__inspect({root?: cssSelector}) -> layout, clipping, overlap, image, navigation and WCAG-contrast findings for what is currently rendered.
(() => {
  const cv = document.createElement("canvas");
  cv.width = cv.height = 1;
  const cx = cv.getContext("2d", { willReadFrequently: true });
  const cache = new Map();
  const rgba = (str) => {                                   // any CSS colour (rgb, color(srgb ...), color-mix result, named) -> [r, g, b, a]
    if (cache.has(str)) return cache.get(str);
    let out = [0, 0, 0, 0];
    try {
      cx.clearRect(0, 0, 1, 1);
      cx.fillStyle = "#010203";
      cx.fillStyle = str;
      cx.fillRect(0, 0, 1, 1);
      const d = cx.getImageData(0, 0, 1, 1).data;
      out = [d[0], d[1], d[2], d[3] / 255];
    } catch { /* keep transparent */ }
    cache.set(str, out);
    return out;
  };
  const lin = (c) => { c /= 255; return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
  const lum = (c) => 0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2]);
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  const over = (fg, bg) => [fg[0] * fg[3] + bg[0] * (1 - fg[3]), fg[1] * fg[3] + bg[1] * (1 - fg[3]), fg[2] * fg[3] + bg[2] * (1 - fg[3]), 1];
  const sig = (el) => {
    const cls = typeof el.className === "string" ? el.className.trim().split(/\s+/).slice(0, 2).join(".") : "";
    return el.tagName.toLowerCase() + (cls ? "." + cls : "");
  };
  const pageBase = () => {
    for (const n of [document.body, document.documentElement]) {
      const c = rgba(getComputedStyle(n).backgroundColor);
      if (c[3] > 0.99) return c;
    }
    return [255, 255, 255, 1];
  };

  // Candidate opaque backgrounds behind an HTML element (several when a gradient is involved), or {unknown} for a photograph.
  function backgrounds(el) {
    const layers = [];
    let node = el, stop = false;
    const er = el.getBoundingClientRect(), cxp = er.left + er.width / 2, cyp = er.top + er.height / 2;
    while (node && node.nodeType === 1 && !stop) {
      if (node !== el && node !== document.body && node !== document.documentElement) {      // an ancestor whose box does not contain the text (e.g. a label positioned outside a thin marker) paints nothing behind it
        const nr = node.getBoundingClientRect();
        if (cxp < nr.left - 1 || cxp > nr.right + 1 || cyp < nr.top - 1 || cyp > nr.bottom + 1) { node = node.parentElement; continue; }
      }
      const s = getComputedStyle(node);
      const bi = s.backgroundImage;
      const c = rgba(s.backgroundColor);
      if (bi && bi !== "none") {
        if (/url\(/.test(bi)) return { unknown: "image background on " + sig(node) };
        const stops = (bi.match(/(rgba?\([^)]*\)|color\([^)]*\)|#[0-9a-f]{3,8})/gi) || []).map(rgba);
        if (stops.length) layers.push({ stops });
        if (stops.length && stops.every((x) => x[3] > 0.99)) stop = true;
      }
      if (c[3] > 0) { layers.push({ color: c }); if (c[3] > 0.99) stop = true; }
      node = node.parentElement;
    }
    let cands = [pageBase()];
    for (let i = layers.length - 1; i >= 0; i--) {
      const L = layers[i];
      if (L.color) cands = cands.map((b) => over(L.color, b));
      else cands = cands.flatMap((b) => L.stops.map((s) => over(s, b)));
    }
    return { cands };
  }
  function svgBackgrounds(el) {
    const svg = el.ownerSVGElement, r = el.getBoundingClientRect();
    const px = r.left + r.width / 2, py = r.top + r.height / 2;
    if (svg) {
      const shapes = svg.querySelectorAll("rect,path,circle,polygon,ellipse");      // later in the document = painted later = on top
      for (let i = shapes.length - 1; i >= 0; i--) {
        const e = shapes[i];
        if (e === el || e.closest("defs,clipPath,mask") || e.contains(el)) continue;
        const b = e.getBoundingClientRect();
        if (px < b.left || px > b.right || py < b.top || py > b.bottom) continue;
        const s = getComputedStyle(e), f = rgba(s.fill), op = parseFloat(s.fillOpacity || "1") * parseFloat(s.opacity || "1");
        if (s.fill !== "none" && f[3] * op > 0.05 && b.width * b.height > r.width * r.height) {
          const below = backgroundsOfPoint(e);
          return { cands: below.map((x) => over([f[0], f[1], f[2], f[3] * op], x)) };
        }
      }
    }
    return backgrounds(svg ? svg.parentElement : el.parentElement);
  }
  function backgroundsOfPoint(svgShape) {
    const svg = svgShape.ownerSVGElement;
    const b = backgrounds(svg ? svg.parentElement : svgShape.parentElement);
    return b.cands || [pageBase()];
  }
  const opacityOf = (el) => { let o = 1; for (let n = el; n && n.nodeType === 1; n = n.parentElement) o *= parseFloat(getComputedStyle(n).opacity || "1"); return o; };
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    const s = getComputedStyle(el);
    return s.display !== "none" && s.visibility !== "hidden" && opacityOf(el) > 0.05;
  };
  const hasOwnText = (el) => [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().length > 0);

  function contrast(rootEl) {
    const groups = new Map();
    let checked = 0, skippedImage = 0, skippedDisabled = 0;
    const all = [rootEl, ...rootEl.querySelectorAll("*")];
    for (const el of all) {
      const tag = el.tagName.toLowerCase();
      if (/^(script|style|noscript|option|optgroup|head|meta|link|title|path|rect|circle|g|defs|use|line|polyline|polygon|svg|img|canvas|video)$/.test(tag)) continue;
      const isField = /^(input|textarea|select)$/.test(tag);
      const svgText = el instanceof SVGElement && /^(text|tspan)$/.test(tag);
      let text = "";
      if (isField) {
        if (el.type === "checkbox" || el.type === "radio" || el.type === "file" || el.type === "hidden") continue;
        text = el.tagName === "SELECT" ? (el.options[el.selectedIndex]?.text || "") : (el.value || el.placeholder || "");
      } else if (svgText) text = el.textContent.trim();
      else if (hasOwnText(el)) text = [...el.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent).join(" ").trim();
      if (!text) continue;
      if (!visible(el) || el.closest("[aria-hidden='true']")) continue;
      if (el.disabled || el.getAttribute("aria-disabled") === "true" || el.closest("[disabled]")) { skippedDisabled++; continue; }
      const s = getComputedStyle(el);
      let fg = rgba(svgText ? s.fill : s.color);
      const isPlaceholder = isField && !el.value && el.placeholder;
      if (isPlaceholder) fg = rgba(getComputedStyle(el, "::placeholder").color);
      fg = [fg[0], fg[1], fg[2], fg[3] * opacityOf(el)];
      const bg = svgText ? svgBackgrounds(el) : backgrounds(el);
      if (bg.unknown) { skippedImage++; continue; }
      let worst = Infinity;
      for (const b of bg.cands) worst = Math.min(worst, ratio(over(fg, b), b));
      const size = parseFloat(s.fontSize), bold = parseInt(s.fontWeight, 10) >= 700;
      const large = size >= 24 || (size >= 18.66 && bold);
      const need = large ? 3 : 4.5;
      checked++;
      if (worst + 0.005 < need) {
        const key = sig(el) + "|" + s.color + "|" + bg.cands.map((c) => c.map(Math.round).join(",")).join(";");
        const g = groups.get(key) || { sel: sig(el), kind: isPlaceholder ? "placeholder" : svgText ? "svg-text" : "text", ratio: worst, need, count: 0, sample: text.slice(0, 40), fg: fg.slice(0, 3).map(Math.round).join(","), bg: bg.cands[0].map(Math.round).join(","), size };
        g.count++; g.ratio = Math.min(g.ratio, worst);
        groups.set(key, g);
      }
    }
    return { checked, skippedImage, skippedDisabled, failures: [...groups.values()].sort((a, b) => a.ratio - b.ratio).slice(0, 25).map((g) => ({ ...g, ratio: +g.ratio.toFixed(2) })) };
  }

  function layout(rootEl) {
    const de = document.documentElement;
    const inScroller = (e) => !!e.closest(".table-wrap,.chat,.cm__scroll,.cm__full,pre,.navbar__links,.scroll-x,[data-scroll]");
    const wide = [...rootEl.querySelectorAll("*")].filter((e) => { const r = e.getBoundingClientRect(); return r.width > 0 && (r.right > (window.__expectW || innerWidth) + 1 || r.left < -1) && !inScroller(e) && getComputedStyle(e).position !== "fixed" && !e.closest("svg"); })
      .slice(0, 5).map((e) => sig(e) + " " + Math.round(e.getBoundingClientRect().left) + ".." + Math.round(e.getBoundingClientRect().right));
    const clipped = [];
    for (const e of rootEl.querySelectorAll("*")) {
      if (clipped.length >= 12) break;
      if (e instanceof SVGElement || !hasOwnText(e) || !visible(e)) continue;
      const s = getComputedStyle(e);
      const hx = /hidden|clip/.test(s.overflowX), hy = /hidden|clip/.test(s.overflowY);
      if (hx && e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 0) clipped.push({ sel: sig(e), axis: "x", ellipsis: s.textOverflow === "ellipsis", text: e.textContent.trim().slice(0, 40), sw: e.scrollWidth, cw: e.clientWidth });
      else if (hy && e.scrollHeight > e.clientHeight + 2 && e.clientHeight > 0 && !/-webkit-box/.test(s.display)) clipped.push({ sel: sig(e), axis: "y", ellipsis: false, text: e.textContent.trim().slice(0, 40), sh: e.scrollHeight, ch: e.clientHeight });
    }
    const spill = [];
    for (const card of rootEl.querySelectorAll(".card,.authcard,.callout,.banner")) {
      if (spill.length >= 8 || !visible(card)) continue;
      const cr = card.getBoundingClientRect();
      for (const e of card.querySelectorAll("*")) {
        if (e instanceof SVGElement || !hasOwnText(e) || !visible(e) || e.closest(".table-wrap,.cm__scroll,pre,[data-scroll]")) continue;
        const r = e.getBoundingClientRect();
        if (r.right > cr.right + 2 || r.left < cr.left - 2) { spill.push(sig(card) + " > " + sig(e) + " " + Math.round(r.left - cr.left) + "/" + Math.round(r.right - cr.right)); break; }
      }
    }
    const overlaps = [];
    const parents = new Set([...rootEl.querySelectorAll(".card,.grid,.row,.field-row,.form-actions,.hero,.main,.container,section,form,ul,ol,nav,.toolbar")].filter(visible));
    for (const p of parents) {
      if (overlaps.length >= 8) break;
      const kids = [...p.children].filter((k) => visible(k) && !/^(absolute|fixed)$/.test(getComputedStyle(k).position) && !(k instanceof SVGElement));
      if (kids.length > 40) continue;
      for (let i = 0; i < kids.length && overlaps.length < 8; i++) {
        const a = kids[i].getBoundingClientRect();
        for (let j = i + 1; j < kids.length; j++) {
          const b = kids[j].getBoundingClientRect();
          const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left), oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
          if (ox > 3 && oy > 3) { overlaps.push(sig(p) + ": " + sig(kids[i]) + " x " + sig(kids[j]) + " " + Math.round(ox) + "x" + Math.round(oy)); break; }
        }
      }
    }
    const small = [...rootEl.querySelectorAll("a[href],button,input:not([type=hidden]),select,textarea,summary,[role=tab]")].filter((e) => {
      if (!visible(e)) return false;
      const r = e.getBoundingClientRect(), s = getComputedStyle(e);
      if (e.type === "checkbox" || e.type === "radio" || e.closest(".switch,.seg")) return false;       // visually hidden native input / wrapped label is the target
      if (e.tagName === "A" && s.display === "inline") return false;
      return r.height < 36 || r.width < 36;
    }).slice(0, 6).map((e) => (e.getAttribute("aria-label") || e.innerText || e.tagName).trim().slice(0, 22) + " " + Math.round(e.getBoundingClientRect().width) + "x" + Math.round(e.getBoundingClientRect().height));
    const imgs = [...rootEl.querySelectorAll("img")].filter(visible);
    const broken = imgs.filter((i) => i.complete && i.naturalWidth === 0).map((i) => i.currentSrc.slice(-60));
    const distorted = imgs.filter((i) => { if (!i.naturalWidth) return false; const r = i.getBoundingClientRect(); const fit = getComputedStyle(i).objectFit; return fit === "fill" && Math.abs((r.width / r.height) / (i.naturalWidth / i.naturalHeight) - 1) > 0.05; }).map((i) => i.currentSrc.slice(-40));
    const nav = document.querySelector(".navbar"), main = document.querySelector(".main,main");
    const rect = (e) => { if (!e) return null; const r = e.getBoundingClientRect(); return { l: Math.round(r.left), r: Math.round(r.right), t: Math.round(r.top), b: Math.round(r.bottom), vis: visible(e) }; };
    return {
      w: (window.__expectW || innerWidth), vw: innerWidth, docW: de.scrollWidth, overflowX: de.scrollWidth > (window.__expectW || innerWidth) + 1, wide, clipped, spill, overlaps, small,
      images: imgs.length, broken, distorted, h1: document.querySelectorAll("h1").length, title: document.title,
      nav: rect(nav), main: rect(main), tabbar: rect(document.querySelector(".tabbar")), toggle: rect(document.querySelector(".navbar__toggle")),
      navLinksClipped: [...document.querySelectorAll(".navbar__links a")].filter((a) => a.scrollWidth > a.clientWidth + 1).length,
    };
  }

  function themeProbe(rootEl) {
    const root = document.documentElement;
    const attr = root.getAttribute("data-theme");
    const dark = (attr === "dark") || (attr === null && matchMedia("(prefers-color-scheme: dark)").matches);
    const bg = rgba(getComputedStyle(document.body).backgroundColor);
    const islands = [];
    if (dark) {
      for (const e of rootEl.querySelectorAll("*")) {
        if (islands.length >= 10) break;
        if (e instanceof SVGElement || /^(img|canvas|video|picture|input|textarea|select|option)$/i.test(e.tagName) || !visible(e)) continue;
        const r = e.getBoundingClientRect();
        if (r.width * r.height < 1500) continue;
        const c = rgba(getComputedStyle(e).backgroundColor);
        if (c[3] > 0.9 && lum(c) > 0.55 && !e.closest(".cm__svg,.avatar-pic,.btn--light,.swatch,[data-keep-light]")) islands.push(sig(e) + " " + c.slice(0, 3).map(Math.round).join(",") + " " + Math.round(r.width) + "x" + Math.round(r.height));
      }
    }
    const controls = [...rootEl.querySelectorAll("input:not([type=hidden]):not([type=checkbox]):not([type=radio]):not([type=file]),select,textarea")].filter(visible).slice(0, 12).map((e) => {
      const s = getComputedStyle(e), b = rgba(s.backgroundColor);
      return { sel: sig(e), bgLum: +lum(b).toFixed(3), scheme: s.colorScheme, color: s.color };
    });
    return { attr, dark, bodyBgLum: +lum(bg).toFixed(3), colorScheme: getComputedStyle(root).colorScheme, islands, controls, ls: (() => { try { return localStorage.getItem("plantify:theme"); } catch { return "blocked"; } })() };
  }

  window.__inspect = (opts = {}) => {
    const rootEl = (opts.root && document.querySelector(opts.root)) || document.body;
    const out = { layout: layout(rootEl), contrast: contrast(rootEl), theme: themeProbe(rootEl) };
    if (opts.root) out.rootFound = !!document.querySelector(opts.root);
    return out;
  };
  window.__synth = (html) => {                       // style probe: render markup inside .main (or body), inspect it, remove it
    const host = document.createElement("div");
    host.setAttribute("data-synthetic", "1");
    host.innerHTML = html;
    (document.querySelector(".main") || document.body).appendChild(host);
    const res = contrast(host);
    host.remove();
    return res;
  };
})();
