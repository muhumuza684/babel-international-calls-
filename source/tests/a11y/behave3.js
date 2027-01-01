const { JSDOM } = require("jsdom"); const fs = require("fs");
const html = fs.readFileSync(process.argv[2] + "/index.html", "utf8");
const ok = (n, c) => console.log((c ? "PASS " : "FAIL ") + n);
async function page(withSpeech = true) {
  const dom = new JSDOM(html, { url: "http://localhost/", runScripts: "dangerously", pretendToBeVisual: true,
    beforeParse(w) {
      w.matchMedia = () => ({ matches: false }); w.fetch = () => Promise.reject(new Error("x"));
      w.WebSocket = class { constructor() { setTimeout(() => this.onclose && this.onclose({ code: 1006 }), 10); } send() {} close() {} };
      w.__answers = []; w.__spoken = [];
      w.speechSynthesis = { speak(u) { w.__spoken.push(u.text); setTimeout(() => u.onend && u.onend(), 1); }, cancel() {} };
      w.SpeechSynthesisUtterance = class { constructor(t) { this.text = t; } };
      if (withSpeech) w.SpeechRecognition = class { start() { if (this.continuous) return; const a = w.__answers.shift(); setTimeout(() => { if (a === undefined) this.onend && this.onend(); else this.onresult({ results: [[{ transcript: a }]] }); }, 3); } stop() {} };
    } });
  const w = dom.window; await new Promise(r => setTimeout(r, 300));
  w.eval('LANG_LIST = [{code:"en",native:"English"},{code:"zh",native:"中文"},{code:"sw",native:"Kiswahili"}]; LANG_NAME.sw = "Kiswahili"; fillLangs();');
  w.__reg = 0; w.document.querySelector("#register").addEventListener("click", () => { w.__reg++; });
  return w;
}
(async () => {
  let w = await page(); w.__answers.push("Kiswahili", "Mwojo", "yes", "I agree");
  await w.guideSignup(); let d = w.document;
  ok("guide: sets the language by voice", w.eval("lang") === "sw");
  ok("guide: fills the name after confirmation", d.querySelector("#name").value === "Mwojo");
  ok("guide: ticks consent only after a spoken yes", d.querySelector("#agree").checked);
  ok("guide: creates the account and queues the tour", w.__reg === 1 && w.localStorage.getItem("babel.tour") === "1");
  ok("guide: spoke the consent summary", w.__spoken.some(s => s.includes("not recorded")));

  w = await page(); w.__answers.push("English", "Ann", "yes", "no"); await w.guideSignup(); d = w.document;
  ok("guide: a spoken no leaves consent unticked and does not register", !d.querySelector("#agree").checked && w.__reg === 0);

  w = await page(false); await w.guideSignup(); ok("guide: without speech recognition it falls back to typing", w.__reg === 0 && w.eval("G.on") === false && w.__spoken.some(s => s.includes("type your answer")));

  w = await page(); w.__answers.push("stop"); await w.guideSignup(); ok("guide: saying stop ends it", w.eval("G.on") === false && d.querySelector("#guide").hidden !== undefined && w.document.querySelector("#guide").hidden);

  w = await page(); w.eval('state = { contacts: [], req_in: [], req_out: [] }'); w.__answers.push("no", "yes", "yes", "yes"); await w.guideTour();
  ok("tour: voice commands, captions and auto-answer switched on by voice", w.eval("A11Y.voice && A11Y.cap && A11Y.auto"));

  w = await page(); w.eval('st = "idle"'); w.__answers.push("stop"); w.handleCommand("help"); await new Promise(r => setTimeout(r, 60));
  ok("the spoken command 'help' starts the guide", w.eval("G.id") >= 1 && w.__spoken.some(s => s.includes("People page")));
  process.exit(0);
})();
