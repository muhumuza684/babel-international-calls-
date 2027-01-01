const { JSDOM } = require("jsdom"); const axe = require("axe-core"); const fs = require("fs");
const dir = process.argv[2];
(async () => {
  for (const file of ["index.html", "admin.html"]) {
    const html = fs.readFileSync(dir + "/" + file, "utf8").replace(/<script>[\s\S]*?<\/script>/, "");
    const en = JSON.parse(fs.readFileSync(dir + "/ui_en.json", "utf8"));
    const dom = new JSDOM(html, { runScripts: "outside-only", pretendToBeVisual: true });
    const w = dom.window, d = w.document;
    d.querySelectorAll("[data-i]").forEach(e => { e.textContent = en[e.dataset.i] ?? ""; });
    d.querySelectorAll("[data-ph]").forEach(e => { e.placeholder = en[e.dataset.ph] ?? ""; });
    d.querySelectorAll("[hidden]").forEach(e => e.removeAttribute("hidden"));
    d.querySelectorAll(".langsel, #uiLang").forEach(s => { for (const [c, n] of [["en", "English"], ["zh", "中文"]]) { const o = d.createElement("option"); o.value = c; o.textContent = n; s.append(o); } });
    for (const [id, t] of [["cName", "Wei"], ["cNum", "1234 5678 · 中文"], ["cAvatar", "W"], ["cTop", "00:12"]]) { const e = d.getElementById(id); if (e) e.textContent = t; }
    w.eval(axe.source);
    const r = await w.axe.run(d, { rules: { "color-contrast": { enabled: false }, region: { enabled: false } } });
    console.log(`\n== ${file}: ${r.violations.length} rule violations, ${r.violations.reduce((a, v) => a + v.nodes.length, 0)} elements, ${r.passes.length} rules passed`);
    for (const v of r.violations) console.log(`- [${v.impact}] ${v.id}: ${v.help} (${v.nodes.length}) e.g. ${v.nodes[0].target.join(" ")}`);
  }
})();
