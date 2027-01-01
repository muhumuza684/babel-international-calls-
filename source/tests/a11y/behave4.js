const { JSDOM } = require("jsdom"); const fs = require("fs");
const html = fs.readFileSync(process.argv[2] + "/index.html", "utf8");
const ok = (n, c) => console.log((c ? "PASS " : "FAIL ") + n);
async function run(kind) {
  const dom = new JSDOM(html, { url: "http://localhost/", runScripts: "dangerously", pretendToBeVisual: true,
    beforeParse(w) {
      w.matchMedia = () => ({ matches: false });
      w.fetch = url => {
        if (!String(url).includes("/api/register")) return Promise.reject(new Error("x"));
        if (kind === "net") return Promise.reject(new TypeError("Failed to fetch"));
        if (kind === "ok") return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve({ token: "t", number: "12345678", name: "Ann", lang: "en", invite: "i", recovery: "ABCDEF123456" }) });
        return Promise.resolve({ ok: false, status: kind, json: () => Promise.resolve({}) });
      };
      w.WebSocket = class { constructor() { setTimeout(() => this.onclose && this.onclose({ code: 1006 }), 10); } send() {} close() {} };
    } });
  const w = dom.window, d = w.document; await new Promise(r => setTimeout(r, 300));
  d.querySelector("#agree").checked = true; d.querySelector("#name").value = "Ann"; d.querySelector("#register").click();
  await new Promise(r => setTimeout(r, 150)); return { toast: d.querySelector("#toast").textContent, homeShown: !d.querySelector("#home").hidden, number: w.eval("me && me.number") };
}
(async () => {
  let r = await run(429); ok("sign-up refused for too many tries says so, not 'Call failed'", r.toast.includes("Too many") && !r.toast.includes("Call failed"));
  r = await run(500); ok("server error says the server had a problem", r.toast.includes("server had a problem"));
  r = await run("net"); ok("no connection says it cannot reach Babel", r.toast.includes("Cannot reach"));
  r = await run("ok"); ok("successful sign-up opens the app with the new number", r.homeShown && r.number === "12345678" && !r.toast.includes("failed"));
  process.exit(0);
})();
