// node qa/lib/summarize_release.mjs <results.json> [--all]   -> aggregated findings of a release_qa run
import fs from "node:fs";
const R = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const all = process.argv.includes("--all");
// records from the first baseline run carry the in-page theme probe under "theme" (a later driver fix renamed our own field to themeName)
const P = R.pages.map((p) => (typeof p.theme === "object" ? { ...p, probe: p.theme, theme: p.theme.dark ? "dark" : "light" } : { ...p, probe: p.probe || p.theme_probe, theme: p.themeName || p.theme }));
const out = [];
out.push(`states: ${P.length}; widths ${[...new Set(P.map((p) => p.width))].join(",")}; themes ${[...new Set(P.map((p) => p.theme))].join(",")}`);
const group = (key) => { const m = new Map(); for (const p of P) { const k = key(p); if (!k) continue; (m.get(k) || m.set(k, []).get(k)).push(`${p.theme}:${p.label}`); } return m; };
const section = (title, m) => { out.push(`\n## ${title}: ${m.size} distinct`); for (const [k, at] of m) out.push(`- ${k}  [${at.length}x] e.g. ${at.slice(0, 3).join(", ")}`); };
section("horizontal overflow (page)", group((p) => (p.layout.overflowX ? p.label.replace(/_\d+$/, "") : null)));
section("wide elements", group((p) => (p.layout.wide.length ? p.layout.wide[0].replace(/ -?\d+\.\.-?\d+$/, "") : null)));
section("clipped text", group((p) => { const c = p.layout.clipped.filter((x) => all || !x.ellipsis); return c.length ? `${c[0].sel} ${c[0].axis} "${c[0].text}"` : null; }));
section("text spilling out of its card", group((p) => (p.layout.spill.length ? p.layout.spill[0].replace(/ -?\d+\/-?\d+$/, "") : null)));
section("overlapping siblings", group((p) => (p.layout.overlaps.length ? p.layout.overlaps[0].replace(/ \d+x\d+$/, "") : null)));
section("broken images", group((p) => (p.layout.broken.length ? p.layout.broken[0] : null)));
section("distorted images", group((p) => (p.layout.distorted.length ? p.layout.distorted[0] : null)));
section("navigation problems", group((p) => {
  const L = p.layout; if (!L.nav) return null;
  if (p.width >= 1024 && L.main && L.nav.vis && L.nav.r > L.main.l + 1) return "sidebar overlaps main";
  if (p.width < 1024 && !L.toggle?.vis && !L.tabbar?.vis && !/login|register|recover|landing/.test(p.label)) return "no toggle/tabbar visible";
  if (L.navLinksClipped) return "nav link text clipped";
  return null;
}));
section("pages with h1 != 1", group((p) => (p.layout.h1 !== 1 ? `${p.label.replace(/_\d+$/, "")} h1=${p.layout.h1}` : null)));
section("small tap targets (<36px) on phones/tablets", group((p) => (p.layout.small.length && p.width < 1024 ? p.layout.small[0].replace(/ \d+x\d+$/, "") : null)));
const cm = new Map();
for (const p of P) for (const f of p.contrast.failures) {
  const k = `${f.sel} (${f.kind}) fg ${f.fg} on ${f.bg} need ${f.need}`;
  const g = cm.get(k) || { min: 99, pages: new Set(), sample: f.sample };
  g.min = Math.min(g.min, f.ratio); g.pages.add(`${p.theme}:${p.label.replace(/_\d+$/, "")}`); cm.set(k, g);
}
out.push(`\n## contrast failures: ${cm.size} distinct`);
for (const [k, g] of [...cm].sort((a, b) => a[1].min - b[1].min)) out.push(`- ${g.min}:1  ${k} "${g.sample}"  pages: ${[...g.pages].slice(0, 5).join(", ")}${g.pages.size > 5 ? " +" + (g.pages.size - 5) : ""}`);
out.push(`contrast coverage: checked ${P.reduce((a, p) => a + p.contrast.checked, 0)} text nodes; skipped (photo background) ${P.reduce((a, p) => a + p.contrast.skippedImage, 0)}`);
const islands = new Map();
for (const p of P.filter((x) => x.theme === "dark")) for (const i of p.probe.islands) islands.set(i.replace(/ \d+x\d+$/, ""), p.label);
out.push(`\n## light-coloured surfaces inside the dark theme: ${islands.size} distinct`);
for (const [k, v] of islands) out.push(`- ${k}  e.g. ${v}`);
const ctl = new Map();
for (const p of P.filter((x) => x.theme === "dark")) for (const c of p.probe.controls) if (c.bgLum > 0.3) ctl.set(`${c.sel} bgLum ${c.bgLum}`, p.label);
out.push(`\n## form controls with a light background in dark: ${ctl.size}`);
for (const [k, v] of ctl) out.push(`- ${k} e.g. ${v}`);
out.push(`dark states whose html color-scheme is not dark: ${P.filter((x) => x.theme === "dark" && x.probe.colorScheme !== "dark").length}`);
out.push(`\n## console / network`);
const cons = R.console.filter((c) => !c.expected);
out.push(`console entries: ${R.console.length} (unexpected ${cons.length}); network >=400: ${R.network.length} (unexpected ${R.network.filter((n) => !n.expected).length})`);
const cg = new Map(); for (const c of cons) { const k = `${c.type}: ${c.text.slice(0, 140)}`; (cg.get(k) || cg.set(k, []).get(k)).push(c.at); }
for (const [k, v] of cg) out.push(`- ${k}  [${v.length}x] e.g. ${v.slice(0, 2).join(", ")}`);
const ng = new Map(); for (const n of R.network.filter((x) => !x.expected)) { const k = `${n.status} ${n.error || ""} ${n.url.slice(0, 100)}`; (ng.get(k) || ng.set(k, []).get(k)).push(n.at); }
for (const [k, v] of ng) out.push(`- NET ${k}  [${v.length}x] e.g. ${v.slice(0, 2).join(", ")}`);
const ex = R.network.filter((x) => x.expected);
out.push(`expected (deliberate wrong-code / invalid-input / missing-record) responses: ${ex.length}: ${[...new Set(ex.map((x) => x.status + " " + x.url.slice(0, 50)))].join("; ")}`);
out.push(`\n## checks: ${(R.checks || []).filter((c) => c.ok).length}/${(R.checks || []).length} passed`);
for (const c of (R.checks || []).filter((c) => !c.ok)) out.push(`- FAIL ${c.name}: ${c.detail}`);
console.log(out.join("\n"));
