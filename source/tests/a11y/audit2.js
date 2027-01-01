const { JSDOM } = require("jsdom"); const axe = require("axe-core"); const fs = require("fs");
const dir = process.argv[2];
(async () => {
  const html = fs.readFileSync(dir + "/index.html", "utf8");
  const dom = new JSDOM(html, { url: "http://localhost/", runScripts: "dangerously", pretendToBeVisual: true,
    beforeParse(w) {
      w.matchMedia = () => ({ matches: false, addEventListener() {}, addListener() {} });
      w.fetch = () => Promise.reject(new Error("offline"));
      w.WebSocket = class { constructor() { this.readyState = 0; setTimeout(() => this.onclose && this.onclose({ code: 1006 }), 10); } send() {} close() {} };
      w.HTMLElement.prototype.focus = function () {};
    } });
  const w = dom.window, d = w.document;
  await new Promise(r => setTimeout(r, 400));
  w.eval(`me = { token: "t", number: "12345678", name: "Ann", lang: "en", invite: "x", recovery: "ABCDEF123456" };
    state = { contacts: [{ number: "11112222", name: "Wei", lang: "zh", online: true }, { number: "33334444", name: "Sam", lang: "sw", online: false }],
              req_in: [{ number: "55556666", name: "Amina", lang: "en" }], req_out: [{ number: "77778888", name: "Joy", lang: "fr" }] };
    call = { id: "c", number: "11112222", name: "Wei", lang: "zh", dir: "in" }; st = "incoming";
    renderPeople(); renderGloss([{ term: "MOQ", hint: "minimum order quantity" }]); render(); showCall();
    openSummary({ call: "c", with: "Wei", min: 3, rows: [["Item", "LED bulbs"]], open: ["Delivery date?"], conf_me: false, conf_them: false });`);
  d.querySelectorAll("[hidden]").forEach(e => e.removeAttribute("hidden"));
  w.eval(axe.source);
  const r = await w.axe.run(d, { rules: { "color-contrast": { enabled: false }, region: { enabled: false } } });
  console.log(`index.html (real script run, all screens shown): ${r.violations.length} violations on ${r.violations.reduce((a, v) => a + v.nodes.length, 0)} elements; ${r.passes.length} rules passed`);
  for (const v of r.violations) console.log(`- [${v.impact}] ${v.id}: ${v.help} (${v.nodes.length}) e.g. ${v.nodes[0].target.join(" ")}`);
  process.exit(0);
})().catch(e => { console.log("harness error:", e.message); process.exit(1); });
