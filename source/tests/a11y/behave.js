const { JSDOM } = require("jsdom"); const fs = require("fs");
(async () => {
  const dom = new JSDOM(fs.readFileSync(process.argv[2] + "/index.html", "utf8"), { url: "http://localhost/", runScripts: "dangerously", pretendToBeVisual: true,
    beforeParse(w) { w.matchMedia = () => ({ matches: false }); w.fetch = () => Promise.reject(new Error("x")); w.WebSocket = class { constructor() { setTimeout(() => this.onclose && this.onclose({ code: 1006 }), 10); } send() {} close() {} }; } });
  const w = dom.window, d = w.document; await new Promise(r => setTimeout(r, 300));
  const ok = (n, c) => console.log((c ? "PASS " : "FAIL ") + n);
  d.querySelector("#addOpen").click(); ok("Add opens the dialog", !d.querySelector("#sheet").hidden);
  d.dispatchEvent(new w.KeyboardEvent("keydown", { key: "Escape" })); ok("Escape closes it", d.querySelector("#sheet").hidden);
  const sel = d.querySelector("#aTxt"); sel.value = "3"; sel.dispatchEvent(new w.Event("change"));
  ok("text size Extra large -> 23px", d.documentElement.style.fontSize === "23px");
  const hc = d.querySelector("#aHc"); hc.checked = true; hc.dispatchEvent(new w.Event("change")); ok("high contrast applied", d.documentElement.dataset.contrast === "high");
  const mo = d.querySelector("#aMo"); mo.checked = true; mo.dispatchEvent(new w.Event("change")); ok("reduce motion applied", d.documentElement.dataset.motion === "reduce");
  ok("settings saved", JSON.parse(w.localStorage.getItem("babel.a11y")).text === "3");
  w.announce("Incoming call: Wei"); await new Promise(r => setTimeout(r, 120)); ok("screen-reader announcement", d.querySelector("#sr").textContent === "Incoming call: Wei");
  w.eval('lang="ar"; render()'); ok("Arabic switches to right-to-left", d.documentElement.dir === "rtl");
  process.exit(0);
})();
