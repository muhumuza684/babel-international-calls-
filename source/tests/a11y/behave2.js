const { JSDOM } = require("jsdom"); const fs = require("fs");
(async () => {
  const dom = new JSDOM(fs.readFileSync(process.argv[2] + "/index.html", "utf8"), { url: "http://localhost/", runScripts: "dangerously", pretendToBeVisual: true,
    beforeParse(w) { w.matchMedia = () => ({ matches: false }); w.fetch = () => Promise.reject(new Error("x")); w.WebSocket = class { constructor() { setTimeout(() => this.onclose && this.onclose({ code: 1006 }), 10); } send() {} close() {} }; } });
  const w = dom.window, d = w.document; await new Promise(r => setTimeout(r, 300));
  const ok = (n, c) => console.log((c ? "PASS " : "FAIL ") + n);
  w.eval(`window.__calls = []; placeCall = n => window.__calls.push(["call", n]); acceptCall = () => window.__calls.push(["accept"]); declineCall = () => window.__calls.push(["decline"]);
    state = { contacts: [{ number: "111", name: "Wei", lang: "zh", online: true }, { number: "222", name: "Sam", lang: "sw", online: false }], req_in: [], req_out: [] }; st = "idle";`);
  const calls = () => w.__calls.map(x => x.join(":")).join(",");
  w.handleCommand("Call Wei."); ok("voice: 'call Wei' dials the online contact", calls() === "call:111");
  w.handleCommand("call sam"); w.__calls.length = 1; await new Promise(r => setTimeout(r, 100));
  ok("voice: offline contact is announced, not dialled", d.querySelector("#sr").textContent.includes("Sam is offline"));
  w.handleCommand("call nobody"); await new Promise(r => setTimeout(r, 100)); ok("voice: unknown name is announced", d.querySelector("#sr").textContent.includes("nobody"));
  w.eval('st = "incoming"'); w.handleCommand("answer"); w.handleCommand("decline"); ok("voice: answer and decline while ringing", calls() === "call:111,accept,decline");
  w.eval('st = "idle"; selectTab("people")'); w.handleCommand("settings"); ok("voice: 'settings' opens Me", !d.querySelector("#p-me").hidden);
  w.eval('A11Y.cap = true'); for (const x of ["a", "b", "c", "d", "e"]) w.addCap({ mine: false, who: "Wei", text: x });
  ok("captions: last 4 lines shown", d.querySelectorAll("#cCap div").length === 4 && !d.querySelector("#cCap").hidden);
  w.eval('audioWs = { readyState: 1, send(m) { window.__sent = m; } }'); d.querySelector("#tIn").value = "Hello there"; d.querySelector("#tSend").click();
  ok("typing: message sent over the call socket", JSON.parse(w.__sent).text === "Hello there" && d.querySelector("#tIn").value === "");
  w.eval('A11Y.auto = true; call = null; st = "idle"'); w.__calls.length = 0;
  w.onSignal({ type: "incoming", call: "c1", from: "111", name: "Wei", lang: "zh" }); ok("auto-answer: waits before answering", calls() === "");
  await new Promise(r => setTimeout(r, 3300)); ok("auto-answer: answers after 3 s", calls() === "accept");
  w.eval('A11Y.voice = true'); w.startVoice(); ok("voice commands refuse politely when the browser has no speech service", w.eval("A11Y.voice") === false && d.querySelector("#toast").textContent.length > 0);
  w.runCmd({ c: "caps_off" }); ok("spoken 'captions off' updates the setting", w.eval("A11Y.cap") === false);
  process.exit(0);
})();
