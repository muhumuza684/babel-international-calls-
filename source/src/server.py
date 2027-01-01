import asyncio
from contextlib import asynccontextmanager
import json
import os
import base64
import io
import math
import re
import secrets
import shutil
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import edge_tts
import numpy as np
import webrtcvad
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI
from pydantic import BaseModel
from scipy.signal import butter, istft, sosfiltfilt, stft

load_dotenv()

# ---------- config ----------
SR = 16000
FRAME = 480                    # 30 ms of 16 kHz audio (what webrtcvad needs)
FRAME_BYTES = FRAME * 2
PAUSE_FRAMES = max(4, int(os.getenv("PAUSE_MS", "450")) // 30)   # silence that ends a phrase
MAX_SEG_FRAMES = int(os.getenv("MAX_SEG_MS", "8000")) // 30      # force a cut on long speech
MIN_VOICED_FRAMES = 12         # ignore blips shorter than ~360 ms
MIN_LOGPROB = float(os.getenv("MIN_LOGPROB", "-1.2"))            # confidence gate
MAX_NO_SPEECH = float(os.getenv("MAX_NO_SPEECH", "0.6"))
CLEAN = os.getenv("CLEAN", "1") == "1"                           # Fourier cleaning on/off
NOISE_FACTOR = float(os.getenv("NOISE_FACTOR", "1.0"))

# Any OpenAI-compatible provider works. Default is Groq.
LLM_KEY = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("XAI_API_KEY")
if not LLM_KEY:
    raise SystemExit("Set LLM_API_KEY in backend/.env")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
llm = AsyncOpenAI(api_key=LLM_KEY, base_url=LLM_BASE_URL)

STT_BACKEND = os.getenv("STT_BACKEND", "local")          # "local" (faster-whisper) or "groq" (hosted Whisper API)
STT_MODEL = os.getenv("STT_MODEL", "whisper-large-v3-turbo")
stt_client = (AsyncOpenAI(api_key=os.getenv("STT_API_KEY") or LLM_KEY, base_url=os.getenv("STT_BASE_URL") or LLM_BASE_URL)
              if STT_BACKEND == "groq" else None)
AZ_KEY = os.getenv("AZURE_SPEECH_KEY", "")                # set both to use a licensed voice instead of the free test voice
AZ_REGION = os.getenv("AZURE_SPEECH_REGION", "")
LOG_TEXT = os.getenv("LOG_TEXT") == "1"                   # never log call text in production
FREE_MINUTES = int(os.getenv("FREE_MINUTES", "20"))
PAY_INFO = os.getenv("PAY_INFO", "Contact BrytMa Tech UG to top up your minutes.")
DATA_DIR = Path(os.getenv("DATA_DIR", str(Path(__file__).resolve().parent)))
DATA_DIR.mkdir(parents=True, exist_ok=True)
ADMIN_KEY = os.getenv("ADMIN_KEY")
if not ADMIN_KEY:
    ADMIN_KEY = secrets.token_urlsafe(12)
    try:
        with open(Path(__file__).resolve().parent / ".env", "a", encoding="utf-8") as _f:
            _f.write(f"\nADMIN_KEY={ADMIN_KEY}\n")
    except OSError:
        pass
    print(f"Admin key (saved to .env): {ADMIN_KEY}", flush=True)

STATS_FILE = DATA_DIR / "stats.json"
try:
    stats = json.loads(STATS_FILE.read_text(encoding="utf-8"))
except Exception:
    stats = {}
for _k in ("calls", "minutes", "stt_s", "llm_chars", "tts_chars", "summaries"):
    stats.setdefault(_k, 0)


def save_stats():
    STATS_FILE.write_text(json.dumps(stats), encoding="utf-8")


TOPUPS_FILE = DATA_DIR / "topups.json"
try:
    topups = json.loads(TOPUPS_FILE.read_text(encoding="utf-8"))
except Exception:
    topups = []


def save_topups():
    TOPUPS_FILE.write_text(json.dumps(topups), encoding="utf-8")


VAPID_SUB = os.getenv("VAPID_SUB", "mailto:admin@example.com")
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "the contact address shown on our website")
VAPID_PEM = DATA_DIR / "vapid_private.pem"
VAPID_PUB = ""
try:
    from cryptography.hazmat.primitives import serialization as _ser
    from cryptography.hazmat.primitives.asymmetric import ec as _ec
    if VAPID_PEM.exists():
        _pk = _ser.load_pem_private_key(VAPID_PEM.read_bytes(), password=None)
    else:
        _pk = _ec.generate_private_key(_ec.SECP256R1())
        VAPID_PEM.write_bytes(_pk.private_bytes(_ser.Encoding.PEM, _ser.PrivateFormat.PKCS8, _ser.NoEncryption()))
    VAPID_PUB = base64.urlsafe_b64encode(
        _pk.public_key().public_bytes(_ser.Encoding.X962, _ser.PublicFormat.UncompressedPoint)).rstrip(b"=").decode()
except Exception as _e:
    print("push notifications disabled:", repr(_e), flush=True)
if STT_BACKEND == "local":
    from faster_whisper import WhisperModel
    stt = WhisperModel(
        os.getenv("WHISPER_MODEL", "small"),
        device=os.getenv("WHISPER_DEVICE", "auto"),
        compute_type=os.getenv("WHISPER_COMPUTE", "int8"),
    )
else:
    stt = None
stt_lock = asyncio.Lock()

GLOSSARY = [
    ("invoice", "发票"), ("purchase order", "采购订单"),
    ("minimum order quantity", "最小起订量"), ("FOB", "离岸价"), ("CIF", "到岸价"),
    ("lead time", "交货周期"), ("unit price", "单价"), ("payment terms", "付款条款"),
    ("shipment", "发货"), ("quotation", "报价"),
]

def _lang(name, native, voice, wcode, iso3, clause=r"[,.;:!?]\s", min_len=18, prompt=None, tts="edge", stt="whisper"):
    return {"name": name, "native": native, "voice": voice, "wcode": wcode, "iso3": iso3,
            "clause": re.compile(clause), "min_len": min_len, "prompt": prompt, "tts": tts, "stt": stt}


LANGS = {
    "en": _lang("English", "English", "en-US-GuyNeural", "en", "eng",
                prompt="Business conversation: " + ", ".join(e for e, _ in GLOSSARY) + "."),
    "zh": _lang("Simplified Chinese", "中文", "zh-CN-XiaoxiaoNeural", "zh", "zho", clause=r"[，。；：！？、]", min_len=6,
                prompt="以下是普通话的商务对话：" + "、".join(z for _, z in GLOSSARY) + "。"),
    "sw": _lang("Swahili", "Kiswahili", "sw-KE-RafikiNeural", "sw", "swa"),
    "lg": _lang("Luganda", "Luganda", "", "lg", "lug", tts="sunbird", stt="sunbird"),
    "fr": _lang("French", "Français", "fr-FR-HenriNeural", "fr", "fra"),
    "ar": _lang("Arabic", "العربية", "ar-SA-HamedNeural", "ar", "ara", clause=r"[،؛؟.!:]\s", min_len=12),
    "es": _lang("Spanish", "Español", "es-ES-AlvaroNeural", "es", "spa"),
    "pt": _lang("Portuguese", "Português", "pt-BR-AntonioNeural", "pt", "por"),
    "hi": _lang("Hindi", "हिन्दी", "hi-IN-MadhurNeural", "hi", "hin", clause=r"[।,.;:!?]\s", min_len=12),
    "de": _lang("German", "Deutsch", "de-DE-ConradNeural", "de", "deu"),
    "ja": _lang("Japanese", "日本語", "ja-JP-KeitaNeural", "ja", "jpn", clause=r"[、。！？；：]", min_len=6),
    "ko": _lang("Korean", "한국어", "ko-KR-InJoonNeural", "ko", "kor"),
    "ru": _lang("Russian", "Русский", "ru-RU-DmitryNeural", "ru", "rus"),
    "tr": _lang("Turkish", "Türkçe", "tr-TR-AhmetNeural", "tr", "tur"),
}

# ---------- Sunbird AI (Luganda speech, translation and voice) ----------
SB_URL = os.getenv("SUNBIRD_URL", "https://api.sunbird.ai")
SB_USER = os.getenv("SUNBIRD_USER", "")
SB_PASS = os.getenv("SUNBIRD_PASSWORD", "")
SB_TIMEOUT = float(os.getenv("SUNBIRD_TIMEOUT", "25"))
_sb = {"token": os.getenv("SUNBIRD_TOKEN", ""), "exp": 0.0}
SUNBIRD_ON = bool(_sb["token"] or (SB_USER and SB_PASS))
# languages whose translation goes through Sunbird (the rest use the LLM); Luganda needs it for everything
SB_TR = {x.strip() for x in os.getenv("SUNBIRD_TR_LANGS", "lg,sw").split(",") if x.strip()} if SUNBIRD_ON else set()
if not SUNBIRD_ON:
    LANGS.pop("lg", None)


def _use_sb(lang: str) -> bool:
    return lang in SB_TR


def _wav_bytes(x: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


async def _sb_token(force: bool = False) -> str:
    if _sb["token"] and not force and (time.time() < _sb["exp"] or not SB_USER):
        return _sb["token"]
    if not SB_USER:
        return _sb["token"]
    import aiohttp
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=SB_TIMEOUT)) as sess:
        async with sess.post(SB_URL + "/auth/token", data={"username": SB_USER, "password": SB_PASS}) as r:
            r.raise_for_status()
            d = await r.json()
    _sb["token"] = d["access_token"]
    _sb["exp"] = time.time() + 6 * 86400
    return _sb["token"]


async def _sb_call(method: str, path: str, json=None, form_fn=None):
    import aiohttp
    for attempt in (0, 1):
        tok = await _sb_token(force=attempt == 1)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=SB_TIMEOUT)) as sess:
            kw = {"json": json} if json is not None else {"data": form_fn()} if form_fn else {}
            async with sess.request(method, SB_URL + path, headers={"Authorization": f"Bearer {tok}"}, **kw) as r:
                if r.status == 401 and attempt == 0:
                    continue
                r.raise_for_status()
                return await (r.json() if "json" in r.headers.get("content-type", "") else r.read())


async def sb_translate(text: str, s: str, t: str) -> str:
    d = await _sb_call("POST", "/tasks/translate", json={"source_language": LANGS[s]["iso3"],
                                                         "target_language": LANGS[t]["iso3"], "text": text})
    o = (d.get("output") if isinstance(d, dict) else None) or {}
    return (o.get("translated_text") or o.get("text") or "").strip()


async def sb_stt(x: np.ndarray, lang: str):
    import aiohttp

    def form():
        f = aiohttp.FormData()
        f.add_field("audio", _wav_bytes(x), filename="seg.wav", content_type="audio/wav")
        f.add_field("language", LANGS[lang]["iso3"])
        return f
    try:
        d = await _sb_call("POST", "/tasks/audio/transcriptions", form_fn=form)
    except Exception as e:
        print("sunbird stt error", repr(e), flush=True)
        return "", False
    text = ""
    if isinstance(d, dict):
        o = d.get("output") if isinstance(d.get("output"), dict) else {}
        for v in (d.get("text"), d.get("transcription"), d.get("audio_transcription"), d.get("transcript"),
                  o.get("text"), o.get("transcription"), o.get("audio_transcription")):
            if v:
                text = str(v).strip()
                break
    return text, len(text) >= 2


async def sb_tts(text: str, lang: str) -> bytes:
    d = await _sb_call("POST", "/tasks/audio/speech", json={"text": text, "language": LANGS[lang]["iso3"], "response_mode": "stream"})
    if isinstance(d, (bytes, bytearray)):
        return bytes(d)
    if isinstance(d, dict):
        o = d.get("output") if isinstance(d.get("output"), dict) else {}
        url = d.get("audio_url") or d.get("url") or o.get("audio_url") or o.get("url")
        if url:
            import aiohttp
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=SB_TIMEOUT)) as sess:
                async with sess.get(url) as r:
                    r.raise_for_status()
                    return await r.read()
    return b""


async def llm_translate(text: str, s: str, t: str, own: str = "") -> str:
    r = await llm.chat.completions.create(model=LLM_MODEL, temperature=0.2, messages=[
        {"role": "system", "content": system_prompt(s, t, own)}, {"role": "user", "content": text}])
    return (r.choices[0].message.content or "").strip()


async def translate_pivot(text: str, s: str, t: str, own: str = ""):
    """Returns (translation, english_version_or_None). English is the pivot when Luganda/Sunbird is involved."""
    if _use_sb(s) and _use_sb(t):
        return await sb_translate(text, s, t), None
    if _use_sb(t):
        mid = text if s == "en" else await llm_translate(text, s, "en", own)
        return await sb_translate(mid, "en", t), mid
    mid = await sb_translate(text, s, "en")
    return (mid if t == "en" else await llm_translate(mid, "en", t)), mid


# ---------- Fourier cleaning ----------
def clean(x: np.ndarray, noise_pcm: bytes) -> np.ndarray:
    """Band-pass, then spectral subtraction using a noise profile taken from
    the silence just before the phrase."""
    sos = butter(4, [80, 7000], btype="band", fs=SR, output="sos")
    x = sosfiltfilt(sos, x)
    n = np.frombuffer(noise_pcm, np.int16).astype(np.float32) / 32768
    if len(n) < 1024:
        return x.astype(np.float32)
    n = sosfiltfilt(sos, n)
    _, _, Zn = stft(n, fs=SR, nperseg=512)
    noise_mag = np.abs(Zn).mean(axis=1, keepdims=True)
    _, _, Z = stft(x, fs=SR, nperseg=512)
    mag = np.abs(Z)
    out = np.maximum(mag - NOISE_FACTOR * noise_mag, 0.1 * mag)   # floor avoids "musical noise"
    _, y = istft(out * np.exp(1j * np.angle(Z)), fs=SR, nperseg=512)
    y = y[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y.astype(np.float32)


# ---------- rooms ----------
@dataclass
class Peer:
    ws: WebSocket
    lang: str
    number: str = ""
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=6))
    history: list = field(default_factory=list)
    muted: bool = False


rooms: dict[str, list[Peer]] = {}
transcripts: dict[str, list] = {}   # call id -> lines, kept in memory only until the call ends


async def safe_json(ws: WebSocket, data: dict):
    try:
        await ws.send_json(data)
    except Exception:
        pass


def other_peer(room: str, me: Peer):
    return next((p for p in rooms.get(room, []) if p is not me), None)


async def notify(room: str):
    for p in rooms.get(room, []):
        o = other_peer(room, p)
        await safe_json(p.ws, {"type": "peer", "connected": o is not None, "lang": o.lang if o else None})


# ---------- phrase segmentation (VAD) ----------
class Segmenter:
    def __init__(self):
        self.vad = webrtcvad.Vad(2)
        self.preroll = deque(maxlen=8)
        self.noise = deque(maxlen=10)
        self.active = False
        self.frames: list[bytes] = []
        self.silence = 0
        self.voiced = 0
        self.run = 0
        self.noise_clip = b""

    def feed(self, frame: bytes):
        """Returns (pcm, noise_clip) when a phrase has just ended, else None."""
        speech = self.vad.is_speech(frame, SR)
        if not self.active:
            self.preroll.append(frame)
            if speech:
                self.run += 1
            else:
                self.run = 0
                self.noise.append(frame)
            if self.run >= 3:
                self.active = True
                self.frames = list(self.preroll)
                self.noise_clip = b"".join(self.noise)
                self.silence = 0
                self.voiced = self.run
            return None
        self.frames.append(frame)
        if speech:
            self.silence = 0
            self.voiced += 1
        else:
            self.silence += 1
        if self.silence >= PAUSE_FRAMES or len(self.frames) >= MAX_SEG_FRAMES:
            result = (b"".join(self.frames), self.noise_clip) if self.voiced >= MIN_VOICED_FRAMES else None
            self.active = False
            self.frames = []
            self.run = 0
            self.preroll.clear()
            return result
        return None


# ---------- speech to text ----------
def _transcribe(x: np.ndarray, lang: str, hint: str = ""):
    segs, _ = stt.transcribe(
        x, language=LANGS[lang]["wcode"], beam_size=1, temperature=0.0,
        condition_on_previous_text=False, initial_prompt=((LANGS[lang]["prompt"] or "") + " " + hint).strip() or None, vad_filter=False,
    )
    segs = list(segs)
    if not segs:
        return "", False
    text = "".join(s.text for s in segs).strip()
    avg_lp = float(np.mean([s.avg_logprob for s in segs]))
    no_speech = max(s.no_speech_prob for s in segs)
    ok = bool(text) and avg_lp > MIN_LOGPROB and no_speech < MAX_NO_SPEECH
    return text, ok


def _g(o, k, d=0.0):
    return o.get(k, d) if isinstance(o, dict) else getattr(o, k, d)


async def _transcribe_api(x: np.ndarray, lang: str, hint: str = ""):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    try:
        r = await stt_client.audio.transcriptions.create(
            file=("seg.wav", buf.getvalue(), "audio/wav"), model=STT_MODEL, language=LANGS[lang]["wcode"],
            response_format="verbose_json", temperature=0.0,
            **({"prompt": ((LANGS[lang]["prompt"] or "") + " " + hint).strip()} if ((LANGS[lang]["prompt"] or "") + hint).strip() else {}))
    except Exception as e:
        print("stt api error", repr(e), flush=True)
        return "", False
    text = (_g(r, "text", "") or "").strip()
    segs = _g(r, "segments", None) or []
    if not text:
        return "", False
    if not segs:
        return text, True
    avg = float(np.mean([_g(sg, "avg_logprob") for sg in segs]))
    nsp = max(_g(sg, "no_speech_prob") for sg in segs)
    return text, avg > MIN_LOGPROB and nsp < MAX_NO_SPEECH


async def transcribe(x: np.ndarray, lang: str, hint: str = ""):
    if LANGS[lang]["stt"] == "sunbird":
        return await sb_stt(x, lang)
    if STT_BACKEND == "groq":
        return await _transcribe_api(x, lang, hint)
    async with stt_lock:
        return await asyncio.to_thread(_transcribe, x, lang, hint)


# ---------- translate (streaming) + speak ----------
def gloss_text(number: str) -> str:
    gl = (users.get(number) or {}).get("glossary", [])
    return "; ".join(f'{g["term"]} = {g["hint"]}' if g["hint"] else f'{g["term"]} (keep unchanged)' for g in gl[:50])


def gloss_terms(number: str) -> str:
    return ", ".join(g["term"] for g in (users.get(number) or {}).get("glossary", [])[:30])[:250]


def system_prompt(src: str, tgt: str, own: str = "") -> str:
    gl = "; ".join(f"{e} = {z}" for e, z in GLOSSARY)
    return (
        f"You are a live business interpreter. Translate the speaker's {LANGS[src]['name']} into {LANGS[tgt]['name']}. "
        "Output ONLY the translation, phrased as natural speech. "
        "Keep every number, price, unit, date and name exact. Never add, explain or answer. "
        "The input is a speech transcript and may contain recognition errors; infer the likely meaning from context. "
        "If the input is a fragment, translate the fragment. "
        "For Chinese output use Simplified Chinese with full-width punctuation. "
        f"Preferred terms: {gl}"
        + (f" The speaker's own glossary (use these renderings; a term with no meaning must be kept unchanged): {own}" if own else "")
    )


def pop_clause(buf: str, lang: str):
    cfg = LANGS[lang]
    end = -1
    for m in cfg["clause"].finditer(buf):
        end = m.end()
    if end >= cfg["min_len"]:
        return buf[:end], buf[end:]
    return None, buf


async def _synth_edge(text: str, voice: str) -> bytes:
    if AZ_KEY and AZ_REGION:
        import aiohttp
        from xml.sax.saxutils import escape
        ssml = f"<speak version='1.0' xml:lang='{voice[:5]}'><voice name='{voice}'>{escape(text)}</voice></speak>"
        async with aiohttp.ClientSession() as sess:
            async with sess.post(f"https://{AZ_REGION}.tts.speech.microsoft.com/cognitiveservices/v1", data=ssml.encode("utf-8"),
                                 headers={"Ocp-Apim-Subscription-Key": AZ_KEY, "Content-Type": "application/ssml+xml",
                                          "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3", "User-Agent": "babel"}) as r:
                r.raise_for_status()
                return await r.read()
    audio = bytearray()
    async for c in edge_tts.Communicate(text, voice).stream():
        if c["type"] == "audio":
            audio += c["data"]
    return bytes(audio)


async def synth(text: str, lang: str) -> bytes:
    if LANGS[lang]["tts"] == "sunbird":
        return await sb_tts(text, lang)
    return await _synth_edge(text, LANGS[lang]["voice"])


async def tts_sender(peer: Peer, lang: str, q: asyncio.Queue):
    while True:
        clause = await q.get()
        if clause is None:
            return
        clause = clause.strip()
        if not clause:
            continue
        stats["tts_chars"] += len(clause)
        try:
            audio = await synth(clause, lang)
            if audio:
                await peer.ws.send_bytes(b"\x01" + bytes(audio))
        except Exception as e:
            print("tts error", repr(e), flush=True)
            await safe_json(peer.ws, {"type": "say", "text": clause})


_NUMWORDS = re.compile(r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|percent)\b|[零一二两三四五六七八九十百千万亿]", re.I)


def _digits(s: str) -> str:
    import unicodedata
    out = []
    for c in s:
        d = unicodedata.decimal(c, None)
        out.append(str(d) if d is not None else c)
    return "".join(out)


def _norm_num(t: str) -> str:
    from decimal import Decimal, InvalidOperation
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", t):
        t = t.replace(",", "")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", t):
        t = t.replace(".", "").replace(",", ".")
    else:
        t = t.replace(",", ".")
    try:
        return format(Decimal(t).normalize(), "f")
    except InvalidOperation:
        return t


def _raw_figs(s: str) -> list:
    return re.findall(r"\d+(?:[.,]\d+)*", _digits(s))


def _figs(s: str) -> list:
    return sorted(_norm_num(t) for t in _raw_figs(s))


def _has_figures(*texts) -> bool:
    return any(t and (re.search(r"\d", _digits(t)) or _NUMWORDS.search(t)) for t in texts)


async def _figure_items(basis: str, langs: list) -> dict:
    want = list(dict.fromkeys(L for L in langs if not _use_sb(L)))
    if "en" not in want:
        want.append("en")
    spec = ", ".join(f'"{L}" = {LANGS[L]["name"]}' for L in want)
    shape = "{" + ",".join(f'"{L}":[...]' for L in want) + "}"
    sysmsg = ('Extract the key figures from the sentence: quantities, prices with currency, dates, durations, percentages. '
              'Each item is short with a 1-3 word label, for example "5,000 pcs", "$0.80 each", "30 days". Use ONLY what the sentence says. '
              'Return JSON like ' + shape + ' with the same items written in these languages: ' + spec + '. Return empty lists if there are none.')
    r = await llm.chat.completions.create(model=LLM_MODEL, temperature=0, response_format={"type": "json_object"},
                                          messages=[{"role": "system", "content": sysmsg}, {"role": "user", "content": basis}])
    data = json.loads(r.choices[0].message.content)
    res = {L: [str(x) for x in (data.get(L) or []) if x][:6] for L in want}
    for L in langs:
        if L not in res:
            async def tr(z):
                try:
                    return await sb_translate(z, "en", L)
                except Exception:
                    return z
            res[L] = [await tr(x) for x in res["en"]]
    return res


async def readback(room: str, me: Peer, other: Peer, src: str, out: str, en):
    """Show both people the figures that were actually delivered, and flag digits that do not match."""
    try:
        if not _has_figures(src, out):
            return
        a, b = _figs(src), _figs(out)
        warn = bool(a and b and a != b)
        basis = en if en else (out if not _use_sb(other.lang) else src)
        langs = [me.lang, other.lang]
        try:
            items = await _figure_items(basis, langs)
            stats["llm_chars"] += len(basis)
        except Exception as e:
            print("readback error", repr(e), flush=True)
            items = {}
        raw = _raw_figs(out)
        for L in langs:
            if not items.get(L):
                items[L] = raw
        if not any(items[L] for L in langs) and not warn:
            return
        mn = (users.get(me.number) or {}).get("name", "")
        on = (users.get(other.number) or {}).get("name", "")
        await safe_json(me.ws, {"type": "readback", "dir": "sent", "who": on, "items": items[me.lang], "warn": warn})
        await safe_json(other.ws, {"type": "readback", "dir": "heard", "who": mn, "items": items[other.lang], "warn": warn})
    except Exception as e:
        print("readback failed", repr(e), flush=True)


async def interpret_pivot(room: str, me: Peer, other: Peer, text: str):
    q: asyncio.Queue = asyncio.Queue()
    sender = asyncio.create_task(tts_sender(other, other.lang, q))
    out, en = "", None
    try:
        await safe_json(other.ws, {"type": "utt"})
        out, en = await translate_pivot(text, me.lang, other.lang, gloss_text(me.number))
        for part in re.split(r"(?<=[.!?。！？])\s+", out):
            if part.strip():
                await q.put(part)
    except Exception as e:
        print("translate error", repr(e), flush=True)
    finally:
        await q.put(None)
        await sender
    if not out:
        await safe_json(me.ws, {"type": "stage", "s": "failed"})
        return
    await safe_json(me.ws, {"type": "stage", "s": "delivered"})
    me.history.append((text, out))
    transcripts.setdefault(room, []).append({"n": me.number, "src": text, "tr": out, "en": en})
    stats["llm_chars"] += len(text) + len(out)
    asyncio.create_task(readback(room, me, other, text, out, en))
    await send_caption(me, other, text, out)
    print(f"[{me.lang}->{other.lang}] {len(text)} chars" if not LOG_TEXT else f"[{me.lang}->{other.lang}] {text}  =>  {out}", flush=True)


async def interpret(room: str, me: Peer, other: Peer, text: str):
    if _use_sb(me.lang) or _use_sb(other.lang):
        return await interpret_pivot(room, me, other, text)
    msgs = [{"role": "system", "content": system_prompt(me.lang, other.lang, gloss_text(me.number))}]
    for s, t in me.history[-3:]:
        msgs += [{"role": "user", "content": s}, {"role": "assistant", "content": t}]
    msgs.append({"role": "user", "content": text})

    q: asyncio.Queue = asyncio.Queue()
    sender = asyncio.create_task(tts_sender(other, other.lang, q))
    full, buf = [], ""
    try:
        await safe_json(other.ws, {"type": "utt"})
        stream = await llm.chat.completions.create(model=LLM_MODEL, messages=msgs, stream=True, temperature=0.2)
        async for ch in stream:
            if not ch.choices:
                continue
            delta = ch.choices[0].delta.content or ""
            buf += delta
            full.append(delta)
            clause, buf = pop_clause(buf, other.lang)
            if clause:
                await q.put(clause)
        if buf.strip():
            await q.put(buf)
    finally:
        await q.put(None)
        await sender
    await safe_json(me.ws, {"type": "stage", "s": "delivered"})
    out = "".join(full)
    me.history.append((text, out))
    transcripts.setdefault(room, []).append({"n": me.number, "src": text, "tr": out, "en": text if me.lang == "en" else (out if other.lang == "en" else None)})
    stats["llm_chars"] += len(text) + len(out)
    asyncio.create_task(readback(room, me, other, text, out, text if me.lang == "en" else (out if other.lang == "en" else None)))
    await send_caption(me, other, text, out)
    if LOG_TEXT:
        print(f"[{me.lang}->{other.lang}] {text}  =>  {out}", flush=True)
    else:
        print(f"[{me.lang}->{other.lang}] {len(text)} chars", flush=True)


# Spoken commands during a call. They work only when the sentence starts with the wake word "Babel",
# are matched on our own server (never sent to a browser speech service), and never reach the other person.
_WAKES = ("babel", "babble", "bable", "babul", "bubble", "巴别")
CMD_WORDS = {
    "en": {"hangup": ["hang up", "end call", "end the call"], "pause": ["pause"], "resume": ["resume", "continue"],
           "repeat": ["repeat", "say again"], "caps_on": ["captions on", "show captions"], "caps_off": ["captions off", "hide captions"]},
    "zh": {"hangup": ["挂断", "结束通话"], "pause": ["暂停"], "resume": ["继续"], "repeat": ["重复", "再说一遍"],
           "caps_on": ["开启字幕", "打开字幕"], "caps_off": ["关闭字幕"]},
    "sw": {"hangup": ["kata simu", "maliza simu"], "pause": ["simama"], "resume": ["endelea"], "repeat": ["rudia"],
           "caps_on": ["washa manukuu"], "caps_off": ["zima manukuu"]},
}


def parse_command(text: str, lang: str):
    t = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()
    rest = None
    for w in _WAKES:
        if t.startswith(w) and (len(t) == len(w) or t[len(w)] == " " or not w.isascii()):
            rest = t[len(w):].strip()
            break
    if rest is None:
        return None
    for cmd in ("hangup", "resume", "pause", "repeat", "caps_on", "caps_off"):
        for phrase in CMD_WORDS["en"][cmd] + CMD_WORDS.get(lang, {}).get(cmd, []):
            if rest == phrase or rest.startswith(phrase + " "):
                return cmd
    return None


async def run_command(room: str, me: Peer, other, cmd: str):
    if cmd == "hangup":
        cid = in_call.get(me.number)
        if cid:
            await send(me.number, {"type": "ended", "call": cid, "reason": "hangup"})
            await end_call(cid, "hangup", by=me.number)
    elif cmd in ("pause", "resume"):
        me.muted = cmd == "pause"
        await safe_json(me.ws, {"type": "cmd", "c": cmd})
    elif cmd == "repeat":
        await safe_json(me.ws, {"type": "cmd", "c": "repeat"})
    elif cmd in ("caps_on", "caps_off"):
        _u(me.number)["captions"] = cmd == "caps_on"
        save_users()
        await safe_json(me.ws, {"type": "cmd", "c": cmd})


async def send_caption(me: Peer, other: Peer, text: str, out: str):
    """Live captions are opt-in per user; nothing is stored."""
    if (users.get(me.number) or {}).get("captions"):
        await safe_json(me.ws, {"type": "caption", "mine": True, "text": text})
    if (users.get(other.number) or {}).get("captions"):
        await safe_json(other.ws, {"type": "caption", "mine": False, "who": (users.get(me.number) or {}).get("name", ""), "text": out})


async def handle_text(room: str, me: Peer, text: str):
    """Typed message: translated and spoken to the other person exactly like speech."""
    other = other_peer(room, me)
    if not other or other.lang == me.lang:
        return
    await safe_json(me.ws, {"type": "stage", "s": "translating"})
    await interpret(room, me, other, text)


async def handle_segment(room: str, me: Peer, pcm: bytes, noise: bytes):
    other = other_peer(room, me)
    if not other or other.lang == me.lang:
        return
    x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    await safe_json(me.ws, {"type": "stage", "s": "translating"})
    if CLEAN:
        x = clean(x, noise)
    text, ok = await transcribe(x, me.lang, gloss_terms(me.number))
    stats["stt_s"] += len(x) / SR
    if not ok:
        await safe_json(me.ws, {"type": "unclear"})
        return
    cmd = parse_command(text, me.lang)
    if cmd:
        await run_command(room, me, other, cmd)
        return
    if me.muted:
        return
    await interpret(room, me, other, text)


async def segment_worker(room: str, me: Peer):
    while True:
        item = await me.queue.get()
        try:
            if isinstance(item, str):
                await handle_text(room, me, item)
            else:
                await handle_segment(room, me, *item)
        except Exception as e:
            print("segment error", repr(e))


# ---------- accounts, presence, calls ----------
USERS_FILE = DATA_DIR / "users.json"
RING_SECONDS = int(os.getenv("RING_SECONDS", "60"))
GRACE_SECONDS = 8


def _load_users() -> dict:
    try:
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


users: dict[str, dict] = _load_users()                       # number -> {name, lang, token}
token_index: dict[str, str] = {u["token"]: n for n, u in users.items()}
presence: dict[str, WebSocket] = {}                          # number -> signaling socket
calls: dict[str, dict] = {}                                  # call id -> {a, b, state, timer}
in_call: dict[str, str] = {}                                 # number -> call id


invite_index: dict[str, str] = {}


def _u(n: str) -> dict:
    u = users[n]
    u.setdefault("contacts", [])
    u.setdefault("req_in", [])
    u.setdefault("req_out", [])
    u.setdefault("credits", FREE_MINUTES)
    u.setdefault("summaries", [])
    u.setdefault("push", [])
    u.setdefault("blocked", [])
    u.setdefault("glossary", [])
    u.setdefault("captions", False)
    if "recovery" not in u:
        u["recovery"] = secrets.token_hex(6).upper()
    if "invite" not in u:
        u["invite"] = secrets.token_urlsafe(8)
    invite_index[u["invite"]] = n
    return u


def _link(a: str, b: str):
    for x, y in ((a, b), (b, a)):
        u = _u(x)
        if y not in u["contacts"]:
            u["contacts"].append(y)
        for k in ("req_in", "req_out"):
            if y in u[k]:
                u[k].remove(y)


def _unlink(a: str, b: str):
    for x, y in ((a, b), (b, a)):
        u = _u(x)
        for k in ("contacts", "req_in", "req_out"):
            if y in u[k]:
                u[k].remove(y)


def _card(n: str) -> dict:
    return {"number": n, "name": users[n]["name"], "lang": users[n]["lang"]}


def build_state(n: str) -> dict:
    u = _u(n)
    return {"type": "state",
            "contacts": [{**_card(c), "online": c in presence} for c in u["contacts"] if c in users],
            "req_in": [_card(c) for c in u["req_in"] if c in users],
            "req_out": [_card(c) for c in u["req_out"] if c in users],
            "credits": u["credits"], "pay": PAY_INFO, "glossary": u["glossary"]}


def save_users():
    tmp = USERS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(users, ensure_ascii=False), encoding="utf-8")
    tmp.replace(USERS_FILE)


for _n in list(users):
    _u(_n)
if users:
    save_users()


async def push_state(*nums):
    for n in dict.fromkeys(nums):
        if n in presence:
            await send(n, build_state(n))


async def push_with_contacts(n: str):
    await push_state(n, *_u(n)["contacts"])


async def send(number: str, data: dict):
    ws = presence.get(number)
    if ws:
        await safe_json(ws, data)


async def end_call(cid: str, reason: str, by: Optional[str] = None):
    c = calls.pop(cid, None)
    if not c:
        return
    if c["state"] == "active" and c.get("t0"):
        asyncio.create_task(finish_call(cid, c, time.time() - c["t0"]))
    timer = c.get("timer")
    if timer and timer is not asyncio.current_task():
        timer.cancel()
    for n in (c["a"], c["b"]):
        if in_call.get(n) == cid:
            in_call.pop(n, None)
        if n != by:
            await send(n, {"type": "ended", "call": cid, "reason": reason})
    for p in list(rooms.get(cid, [])):
        try:
            await p.ws.close()
        except Exception:
            pass


PUSH_TXT = {"en": {"call": "Incoming call", "req": "wants to connect"}, "zh": {"call": "来电", "req": "想与你联系"}}


def _send_push(sub: dict, payload: dict):
    from pywebpush import webpush
    webpush(subscription_info=sub, data=json.dumps(payload, ensure_ascii=False), vapid_private_key=str(VAPID_PEM),
            vapid_claims={"sub": VAPID_SUB}, ttl=60)


async def notify_push(number: str, title: str, kind: str):
    if number not in users or not VAPID_PUB:
        return
    u = _u(number)
    body = PUSH_TXT[u["lang"]][kind]
    for sub in list(u["push"]):
        try:
            await asyncio.to_thread(_send_push, sub, {"title": title, "body": body, "tag": "call" if kind == "call" else "req"})
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code in (404, 410):
                u["push"] = [x for x in u["push"] if x.get("endpoint") != sub.get("endpoint")]
                save_users()
            else:
                print("push error", repr(e), flush=True)


async def summarize(log: list, langs: set):
    lines = "\n".join(f'{users[x["n"]]["name"]} ({users[x["n"]]["lang"]}): {x.get("en") or x["src"]}' for x in log if x["n"] in users)
    want = ["en"] + sorted(L for L in langs if L != "en" and not _use_sb(L))
    spec = ", ".join(f'"{L}" = {LANGS[L]["name"]}' for L in want)
    one = ",".join(f'"{L}":[label,value]' for L in want)
    txt = ",".join(f'"{L}":text' for L in want)
    sysmsg = ('You write neutral minutes of a business phone call between two people, from a transcript. '
              'Use ONLY facts explicitly stated. Never invent or guess numbers, names or terms. '
              'Return JSON: {"rows":[{' + one + '}],"open":[{' + txt + '}]}. '
              'rows = items agreed or stated: product, quantity, price, delivery, payment terms, deadlines. '
              'open = questions or points left unresolved. Write every item in each of these languages: ' + spec + '. '
              'If no business terms were discussed return {"rows":[],"open":[]}.')
    try:
        r = await llm.chat.completions.create(model=LLM_MODEL, temperature=0, response_format={"type": "json_object"},
                                              messages=[{"role": "system", "content": sysmsg}, {"role": "user", "content": lines}])
        data = json.loads(r.choices[0].message.content)
        rows, opn = {L: [] for L in want}, {L: [] for L in want}
        for it in data.get("rows", []):
            for L in want:
                v = it.get(L)
                if isinstance(v, list) and len(v) == 2:
                    rows[L].append([str(v[0]), str(v[1])])
        for it in data.get("open", []):
            for L in want:
                if isinstance(it.get(L), str):
                    opn[L].append(it[L])
        for L in langs:
            if L in rows:
                continue
            async def tr(z):
                try:
                    return await sb_translate(z, "en", L)
                except Exception:
                    return z
            rows[L] = [[await tr(k), await tr(v)] for k, v in rows["en"]]
            opn[L] = [await tr(o) for o in opn["en"]]
        return {"rows": rows, "open": opn}
    except Exception as e:
        print("summary error", repr(e))
        return None


async def finish_call(cid: str, c: dict, dur: float):
    try:
        await _finish_call(cid, c, dur)
    except Exception as e:
        print("finish_call error", repr(e), flush=True)


async def _finish_call(cid: str, c: dict, dur: float):
    """Bill the caller, then write a summary from the in-memory transcript (which is then discarded)."""
    a, b = c["a"], c["b"]
    minutes = max(1, math.ceil(dur / 60))
    payer = _u(a)
    payer["credits"] = max(0, payer["credits"] - minutes)
    stats["calls"] += 1
    stats["minutes"] += dur / 60
    log = transcripts.pop(cid, [])
    summ = await summarize(log, {users[a]["lang"], users[b]["lang"]}) if log else None
    ts = int(time.time())
    if summ:
        stats["summaries"] += 1
        for me_n, peer in ((a, b), (b, a)):
            L = users[me_n]["lang"]
            u = _u(me_n)
            u["summaries"].insert(0, {"call": cid, "peer": peer, "with": users[peer]["name"], "ts": ts, "min": minutes,
                                      "rows": summ["rows"][L], "open": summ["open"][L], "conf_me": False, "conf_them": False})
            del u["summaries"][30:]
    save_users()
    save_stats()
    await push_state(a, b)
    if summ:
        for n in (a, b):
            await send(n, {"type": "summary", "rec": _u(n)["summaries"][0], "open": True})


async def ring_timeout(cid: str):
    await asyncio.sleep(RING_SECONDS)
    c = calls.get(cid)
    if c and c["state"] == "ringing":
        await end_call(cid, "no_answer")


async def grace_check(room: str, number: str):
    """If an audio socket drops and does not come back, end the call."""
    await asyncio.sleep(GRACE_SECONDS)
    c = calls.get(room)
    if c and c["state"] == "active" and not any(p.number == number for p in rooms.get(room, [])):
        await end_call(room, "connection_lost")


async def on_signal(me: str, m: dict):
    t = m.get("type")
    if t == "call":
        to = str(m.get("to", "")).replace(" ", "")
        if to == me:
            return await send(me, {"type": "unavailable", "reason": "self"})
        if to not in users:
            return await send(me, {"type": "unavailable", "reason": "unknown"})
        if to not in _u(me)["contacts"]:
            return await send(me, {"type": "unavailable", "reason": "not_contact"})
        if _u(me)["credits"] <= 0:
            return await send(me, {"type": "unavailable", "reason": "no_credits"})
        if to in in_call or me in in_call:
            return await send(me, {"type": "unavailable", "reason": "busy"})
        if to not in presence and not _u(to)["push"]:
            return await send(me, {"type": "unavailable", "reason": "offline"})
        cid = secrets.token_hex(8)
        calls[cid] = {"a": me, "b": to, "state": "ringing"}
        calls[cid]["timer"] = asyncio.create_task(ring_timeout(cid))
        in_call[me] = in_call[to] = cid
        await send(to, {"type": "incoming", "call": cid, "from": me,
                        "name": users[me]["name"], "lang": users[me]["lang"]})
        if to not in presence:
            asyncio.create_task(notify_push(to, users[me]["name"], "call"))
        await send(me, {"type": "ringing", "call": cid, "to": to,
                        "name": users[to]["name"], "lang": users[to]["lang"]})
    elif t == "accept":
        cid = m.get("call")
        c = calls.get(cid)
        if not c or c["b"] != me or c["state"] != "ringing":
            return
        c["state"] = "active"
        c["t0"] = time.time()
        c["timer"].cancel()
        await send(c["a"], {"type": "accepted", "call": cid})
        await send(c["b"], {"type": "accepted", "call": cid})
    elif t == "decline":
        cid = m.get("call")
        c = calls.get(cid)
        if c and c["b"] == me and c["state"] == "ringing":
            await end_call(cid, "declined", by=me)
    elif t == "hangup":
        cid = m.get("call")
        c = calls.get(cid)
        if c and me in (c["a"], c["b"]):
            await end_call(cid, "cancelled" if c["state"] == "ringing" else "hangup", by=me)
    elif t == "add":
        to = str(m.get("to", "")).replace(" ", "")
        if to == me:
            return await send(me, {"type": "add_result", "ok": False, "reason": "self"})
        if to not in users:
            return await send(me, {"type": "add_result", "ok": False, "reason": "unknown"})
        u = _u(me)
        if me in _u(to)["blocked"]:
            return await send(me, {"type": "add_result", "ok": True})
        if to in u["contacts"]:
            return await send(me, {"type": "add_result", "ok": False, "reason": "already"})
        if to in u["req_out"]:
            return await send(me, {"type": "add_result", "ok": False, "reason": "pending"})
        if me in _u(to)["req_out"]:
            _link(me, to)
        else:
            u["req_out"].append(to)
            _u(to)["req_in"].append(me)
            if to not in presence:
                asyncio.create_task(notify_push(to, users[me]["name"], "req"))
        save_users()
        await send(me, {"type": "add_result", "ok": True})
        await push_state(me, to)
    elif t == "req_accept":
        frm = str(m.get("from", ""))
        if frm in users and frm in _u(me)["req_in"]:
            _link(me, frm)
            save_users()
            await push_state(me, frm)
    elif t == "req_decline":
        frm = str(m.get("from", ""))
        if frm in users:
            _u(me)["req_in"] = [x for x in _u(me)["req_in"] if x != frm]
            _u(frm)["req_out"] = [x for x in _u(frm)["req_out"] if x != me]
            save_users()
            await push_state(me, frm)
    elif t == "remove":
        other = str(m.get("number", ""))
        if other in users:
            _unlink(me, other)
            if m.get("block") and other not in _u(me)["blocked"]:
                _u(me)["blocked"].append(other)
            save_users()
            await push_state(me, other)
    elif t == "pref":
        if "captions" in m:
            _u(me)["captions"] = bool(m["captions"])
            save_users()
    elif t == "gloss_add":
        term = str(m.get("term", "")).strip()[:60]
        hint = str(m.get("hint", "")).strip()[:120]
        u = _u(me)
        if term and len(u["glossary"]) < 50 and not any(g["term"].lower() == term.lower() for g in u["glossary"]):
            u["glossary"].append({"term": term, "hint": hint})
            save_users()
            await push_state(me)
    elif t == "gloss_del":
        u = _u(me)
        try:
            i = int(m.get("i", -1))
        except (TypeError, ValueError):
            i = -1
        if 0 <= i < len(u["glossary"]):
            del u["glossary"][i]
            save_users()
            await push_state(me)
    elif t == "push_sub":
        sub = m.get("sub")
        keys = sub.get("keys") if isinstance(sub, dict) else None
        if (isinstance(sub, dict) and isinstance(sub.get("endpoint"), str) and sub["endpoint"].startswith("https://")
                and isinstance(keys, dict) and keys.get("p256dh") and keys.get("auth")):
            u = _u(me)
            u["push"] = [x for x in u["push"] if x.get("endpoint") != sub["endpoint"]]
            u["push"].insert(0, {"endpoint": sub["endpoint"], "keys": {"p256dh": keys["p256dh"], "auth": keys["auth"]}})
            del u["push"][3:]
            save_users()
    elif t == "topup_request":
        ref = str(m.get("ref", "")).strip()[:80]
        pending = sum(1 for x in topups if x["number"] == me and x["status"] == "pending")
        if ref and pending < 5:
            topups.append({"id": secrets.token_hex(4), "number": me, "name": users[me]["name"], "ref": ref,
                           "ts": int(time.time()), "status": "pending"})
            save_topups()
            await send(me, {"type": "topup_ack"})
    elif t == "delete_account":
        u = _u(me)
        cid = in_call.get(me)
        if cid:
            await end_call(cid, "hangup", by=me)
        others = set(u["contacts"]) | set(u["req_in"]) | set(u["req_out"])
        for o in others:
            if o in users:
                _unlink(me, o)
        token_index.pop(u["token"], None)
        invite_index.pop(u["invite"], None)
        users.pop(me, None)
        save_users()
        await send(me, {"type": "deleted"})
        ws0 = presence.pop(me, None)
        if ws0:
            try:
                await ws0.close()
            except Exception:
                pass
        await push_state(*others)
    elif t == "confirm":
        cid = str(m.get("call", ""))
        rec = next((r for r in _u(me)["summaries"] if r["call"] == cid), None)
        if rec and not rec["conf_me"]:
            rec["conf_me"] = True
            peer = rec["peer"]
            orec = next((r for r in _u(peer)["summaries"] if r["call"] == cid), None) if peer in users else None
            if orec:
                orec["conf_them"] = True
            save_users()
            await send(me, {"type": "summary", "rec": rec, "open": False})
            if orec:
                await send(peer, {"type": "summary", "rec": orec, "open": False})
    elif t == "join_invite":
        n = invite_index.get(str(m.get("code", "")))
        if not n:
            return await send(me, {"type": "add_result", "ok": False, "reason": "bad_code"})
        if n == me:
            return await send(me, {"type": "add_result", "ok": False, "reason": "self"})
        if me in _u(n)["blocked"]:
            return await send(me, {"type": "add_result", "ok": False, "reason": "bad_code"})
        _link(me, n)
        save_users()
        await send(me, {"type": "add_result", "ok": True, "name": users[n]["name"]})
        await push_state(me, n)


# ---------- app ----------
@asynccontextmanager
async def _lifespan(_app):
    task = asyncio.create_task(_backup_loop())
    yield
    task.cancel()


app = FastAPI(lifespan=_lifespan)


class RegisterIn(BaseModel):
    name: str = ""
    lang: str = "en"
    agree: bool = False


class ProfileIn(BaseModel):
    token: str
    name: Optional[str] = None
    lang: Optional[str] = None


def _ip(request: Request) -> str:
    return request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "?")


reg_log: dict[str, list[float]] = {}


def _rate_ok(ip: str, limit: int = 10, window: float = 3600.0) -> bool:
    now = time.time()
    hits = [t for t in reg_log.get(ip, []) if now - t < window]
    ok = len(hits) < limit
    if ok:
        hits.append(now)
    reg_log[ip] = hits
    return ok


class RestoreIn(BaseModel):
    number: str
    code: str


@app.post("/api/restore")
async def restore(body: RestoreIn, request: Request):
    if not _rate_ok("rst:" + _ip(request), 10):
        raise HTTPException(429, "slow down")
    n = body.number.replace(" ", "")
    code = body.code.replace("-", "").replace(" ", "").upper()
    if n not in users or not secrets.compare_digest(_u(n)["recovery"], code):
        raise HTTPException(404)
    u = _u(n)
    return {"number": n, "token": u["token"], "name": u["name"], "lang": u["lang"], "invite": u["invite"], "recovery": u["recovery"]}


@app.get("/api/languages")
async def languages():
    return [{"code": k, "native": v["native"], "name": v["name"]} for k, v in LANGS.items()]


UI_DIR = DATA_DIR / "ui"
UI_DIR.mkdir(parents=True, exist_ok=True)
_ui_locks: dict = {}
_ui_tried: dict = {}
_PH = re.compile(r"\{[a-z]+\}")


def _ui_en() -> dict:
    return json.loads((WEB_DIR / "ui_en.json").read_text(encoding="utf-8"))


async def _ui_translate(lang: str, items: dict) -> dict:
    out = {}
    if lang == "lg":                       # Luganda: Sunbird, string by string (strings with placeholders stay English)
        sem = asyncio.Semaphore(4)

        async def one(k, v):
            if _PH.search(v):
                return
            async with sem:
                try:
                    tr = await sb_translate(v, "en", lang)
                except Exception:
                    return
            if tr:
                out[k] = tr
        await asyncio.gather(*(one(k, v) for k, v in items.items()))
        return out
    keys = list(items)
    for i in range(0, len(keys), 30):
        chunk = {k: items[k] for k in keys[i:i + 30]}
        sysmsg = ("Translate these mobile-app interface strings from English to " + LANGS[lang]["name"] + ". "
                  "Return a JSON object with the same keys. Keep placeholders such as {n}, {m}, {l} unchanged, keep symbols like … · • "
                  "and the names Babel and BrytMa Tech UG. Keep each string short and natural for a phone app.")
        try:
            r = await llm.chat.completions.create(model=LLM_MODEL, temperature=0, response_format={"type": "json_object"},
                                                  messages=[{"role": "system", "content": sysmsg},
                                                            {"role": "user", "content": json.dumps(chunk, ensure_ascii=False)}])
            data = json.loads(r.choices[0].message.content)
        except Exception as e:
            print("ui translate error", lang, repr(e), flush=True)
            continue
        for k, v in data.items():
            if k in chunk and isinstance(v, str) and v.strip() and sorted(_PH.findall(v)) == sorted(_PH.findall(chunk[k])):
                out[k] = v
    return out


async def ui_pack(lang: str) -> dict:
    if lang in ("en", "zh") or lang not in LANGS:
        return {}
    async with _ui_locks.setdefault(lang, asyncio.Lock()):
        en = _ui_en()
        cf = UI_DIR / f"{lang}.json"
        try:
            cache = json.loads(cf.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
        todo = {k: v for k, v in en.items() if k not in cache or cache[k][0] != v}
        if todo and time.time() - _ui_tried.get(lang, 0) > 600:
            _ui_tried[lang] = time.time()
            for k, v in (await _ui_translate(lang, todo)).items():
                cache[k] = [en[k], v]
            cf.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        pack = {k: v[1] for k, v in cache.items() if k in en and v[0] == en[k]}
        try:
            ov = json.loads((UI_DIR / f"{lang}.override.json").read_text(encoding="utf-8"))
            pack.update({k: v for k, v in ov.items() if k in en and v})
        except Exception:
            pass
        return pack


@app.get("/api/ui/{lang}")
async def api_ui(lang: str):
    return await ui_pack(lang)


@app.get("/api/push-key")
async def push_key():
    return {"key": VAPID_PUB}


_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>:root{color-scheme:light dark}body{font-family:system-ui,"Segoe UI",sans-serif;max-width:680px;margin:0 auto;padding:24px;line-height:1.6}h1{font-size:1.6rem}h2{font-size:1.1rem;margin-top:1.6em}</style></head><body>
<h1>{title}</h1><p><small>Babel, built in Uganda by BrytMa Tech UG. Last updated 14 October 2026.</small></p>{body}</body></html>"""
_PRIVACY = """<h2>What we collect</h2><p>Your name, your language, the contacts you add, your minute balance, and the call summaries described below. We do not ask for your phone number or email.</p>
<h2>Your calls</h2><p>Call audio is processed live so each person can hear the other in their own language. Audio is not stored. While a call is in progress, the words spoken are kept in server memory only so we can write a short summary of key terms after the call. They are deleted when the summary is made.</p>
<h2>Call summaries</h2><p>Summaries (items, quantities, prices, delivery and payment terms, open questions) are stored on our server and shown only to the two people on the call, until you delete your account.</p>
<h2>Other companies that process data for us</h2><p>To transcribe and translate, short pieces of audio and text are sent to our AI and speech providers (currently Groq, and Microsoft for text-to-speech). Their own terms apply to that processing.</p>
<h2>Your choices</h2><p>You can delete your account, contacts and summaries at any time from the Me tab. To ask about your data, write to {email}.</p>
<h2>Law</h2><p>We handle personal data in line with Uganda's Data Protection and Privacy Act, 2019.</p>"""
_TERMS = """<h2>The service</h2><p>Babel provides live voice interpretation between two people who have connected with each other. Calls use minutes. Whoever places the call pays, and receiving is free.</p>
<h2>Accuracy</h2><p>Translations and summaries are produced automatically and can contain mistakes. Do not rely on them alone for contracts, payments or safety. Confirm important terms in writing.</p>
<h2>Acceptable use</h2><p>Do not use Babel for unlawful, abusive or deceptive purposes, or to contact people who have not agreed to connect. We may suspend accounts that do.</p>
<h2>Minutes and payments</h2><p>Minutes are added after we confirm your payment. To ask about a refund, contact us.</p>
<h2>Changes</h2><p>We may change the service or these terms. Continuing to use Babel means you accept the changes.</p>
<h2>Contact</h2><p>{email}</p>"""


def _page(title: str, body: str):
    from html import escape
    return HTMLResponse(_PAGE.replace("{title}", title).replace("{body}", body.replace("{email}", escape(CONTACT_EMAIL))))


@app.get("/privacy.html")
async def privacy_page():
    return _page("Privacy Policy", _PRIVACY)


@app.get("/terms.html")
async def terms_page():
    return _page("Terms of Use", _TERMS)


def _backup():
    d = DATA_DIR / "backups"
    d.mkdir(exist_ok=True)
    day = time.strftime("%Y%m%d")
    for f in (USERS_FILE, STATS_FILE, TOPUPS_FILE):
        if f.exists():
            shutil.copy2(f, d / f"{f.stem}-{day}{f.suffix}")
    for stem in ("users", "stats", "topups"):
        for f in sorted(d.glob(f"{stem}-*.json"))[:-14]:
            f.unlink()


async def _backup_loop():
    while True:
        try:
            _backup()
        except Exception as e:
            print("backup error", repr(e), flush=True)
        await asyncio.sleep(6 * 3600)


@app.get("/api/base")
async def api_base():
    return {"url": os.getenv("BABEL_LAN_URL", "")}


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.post("/api/register")
async def register(body: RegisterIn, request: Request):
    ip = _ip(request)
    if not _rate_ok(ip):
        raise HTTPException(429, "slow down")
    if not body.agree:
        raise HTTPException(400, "agree")
    if len(users) >= 10000:
        raise HTTPException(503, "full")
    name = body.name.strip()[:30] or "Guest"
    lang = body.lang if body.lang in LANGS else "en"
    while True:
        number = str(10_000_000 + secrets.randbelow(90_000_000))
        if number not in users:
            break
    token = secrets.token_urlsafe(24)
    users[number] = {"name": name, "lang": lang, "token": token}
    token_index[token] = number
    _u(number)["agreed_at"] = int(time.time())
    save_users()
    return {"number": number, "token": token, "name": name, "lang": lang, "invite": users[number]["invite"],
            "recovery": users[number]["recovery"]}


@app.get("/api/me")
async def api_me(token: str = ""):
    n = token_index.get(token)
    if not n:
        raise HTTPException(404)
    u = users[n]
    return {"number": n, "name": u["name"], "lang": u["lang"], "invite": _u(n)["invite"], "recovery": _u(n)["recovery"]}


@app.post("/api/profile")
async def api_profile(body: ProfileIn):
    n = token_index.get(body.token)
    if not n:
        raise HTTPException(404)
    if body.name is not None:
        users[n]["name"] = body.name.strip()[:30] or "Guest"
    if body.lang in LANGS:
        users[n]["lang"] = body.lang
    save_users()
    await push_with_contacts(n)
    return {"ok": True}


def _admin(key: str) -> bool:
    return secrets.compare_digest(key or "", ADMIN_KEY)


@app.get("/api/admin/stats")
async def admin_stats(key: str = ""):
    if not _admin(key):
        raise HTTPException(403)
    mins = max(stats["minutes"], 0.01)
    return {"stats": stats,
            "per_minute": {k: stats[k] / mins for k in ("stt_s", "llm_chars", "tts_chars")},
            "users": [{"number": n, "name": u["name"], "lang": u["lang"], "credits": u.get("credits", 0),
                       "contacts": len(u.get("contacts", []))} for n, u in users.items()]}


class CreditIn(BaseModel):
    key: str
    number: str
    minutes: int


@app.post("/api/admin/credit")
async def admin_credit(body: CreditIn):
    if not _admin(body.key):
        raise HTTPException(403)
    n = body.number.replace(" ", "")
    if n not in users:
        raise HTTPException(404)
    u = _u(n)
    u["credits"] = max(0, u["credits"] + body.minutes)
    save_users()
    await push_state(n)
    return {"credits": u["credits"]}


@app.get("/api/admin/ui")
async def admin_ui(key: str = "", lang: str = ""):
    if not _admin(key):
        raise HTTPException(403)
    if lang not in LANGS or lang in ("en", "zh"):
        raise HTTPException(404)
    pack = await ui_pack(lang)
    return {"rows": [{"k": k, "en": v, "cur": pack.get(k, "")} for k, v in _ui_en().items()]}


class UiSave(BaseModel):
    key: str
    lang: str
    strings: dict


@app.post("/api/admin/ui")
async def admin_ui_save(body: UiSave):
    if not _admin(body.key):
        raise HTTPException(403)
    if body.lang not in LANGS or body.lang in ("en", "zh"):
        raise HTTPException(404)
    of = UI_DIR / f"{body.lang}.override.json"
    try:
        cur = json.loads(of.read_text(encoding="utf-8"))
    except Exception:
        cur = {}
    for k, v in body.strings.items():
        if isinstance(v, str) and v.strip():
            cur[k] = v.strip()[:300]
        else:
            cur.pop(k, None)
    of.write_text(json.dumps(cur, ensure_ascii=False), encoding="utf-8")
    return {"saved": len(body.strings)}


class KeyIn(BaseModel):
    key: str


async def _gen_all():
    for L in list(LANGS):
        await ui_pack(L)


@app.post("/api/admin/ui/generate")
async def admin_ui_generate(body: KeyIn):
    if not _admin(body.key):
        raise HTTPException(403)
    asyncio.create_task(_gen_all())
    return {"started": True}


@app.get("/api/admin/topups")
async def admin_topups(key: str = ""):
    if not _admin(key):
        raise HTTPException(403)
    return [x for x in topups if x["status"] == "pending"]


class TopupAct(BaseModel):
    key: str
    id: str
    approve: bool
    minutes: int = 0


@app.post("/api/admin/topups/act")
async def admin_topup_act(body: TopupAct):
    if not _admin(body.key):
        raise HTTPException(403)
    x = next((r for r in topups if r["id"] == body.id and r["status"] == "pending"), None)
    if not x:
        raise HTTPException(404)
    x["status"] = "approved" if body.approve else "rejected"
    if body.approve and x["number"] in users:
        _u(x["number"])["credits"] += max(0, body.minutes)
        save_users()
        await push_state(x["number"])
    save_topups()
    return {"ok": True}


@app.websocket("/signal")
async def signal(ws: WebSocket, token: str = ""):
    await ws.accept()
    number = token_index.get(token)
    if not number:
        await ws.close(code=1008)
        return
    old = presence.get(number)
    presence[number] = ws
    if old is not None:
        try:
            await old.close()
        except Exception:
            pass
    await push_with_contacts(number)
    await send(number, {"type": "summaries", "list": _u(number)["summaries"]})
    cid0 = in_call.get(number)
    c0 = calls.get(cid0) if cid0 else None
    if c0 and c0["state"] == "ringing" and c0["b"] == number:       # woke up from a push: ring now
        a0 = c0["a"]
        await send(number, {"type": "incoming", "call": cid0, "from": a0, "name": users[a0]["name"], "lang": users[a0]["lang"]})
    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if isinstance(msg, dict):
                await on_signal(number, msg)
    except Exception:
        pass
    finally:
        if presence.get(number) is ws:
            presence.pop(number, None)
            cid = in_call.get(number)
            c = calls.get(cid) if cid else None
            if c and c["state"] == "ringing":
                await end_call(cid, "cancelled" if number == c["a"] else "offline", by=number)
            if number in users:
                await push_with_contacts(number)


@app.websocket("/ws/{room}")
async def ws_endpoint(ws: WebSocket, room: str, token: str = ""):
    """Audio socket for one active call. Language comes from the user's profile,
    never from the client, so the translation direction cannot be spoofed."""
    await ws.accept()
    number = token_index.get(token)
    call = calls.get(room)
    if not number or not call or call["state"] != "active" or number not in (call["a"], call["b"]):
        await ws.close(code=1008)
        return
    lang = users[number]["lang"]
    peers = rooms.setdefault(room, [])
    for old in [p for p in peers if p.number == number]:
        peers.remove(old)
        try:
            await old.ws.close()
        except Exception:
            pass

    me = Peer(ws, lang, number)
    peers.append(me)
    await notify(room)
    worker = asyncio.create_task(segment_worker(room, me))
    seg = Segmenter()
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text"):
                try:
                    j = json.loads(msg["text"])
                except ValueError:
                    continue
                if isinstance(j, dict) and j.get("type") == "numbers_wrong":
                    o = other_peer(room, me)
                    if o:
                        await safe_json(o.ws, {"type": "numbers_wrong", "who": (users.get(number) or {}).get("name", "")})
                if isinstance(j, dict) and j.get("type") == "say_text":
                    txt = str(j.get("text", "")).strip()[:500]
                    if txt and other_peer(room, me):
                        try:
                            me.queue.put_nowait(txt)
                        except asyncio.QueueFull:
                            pass
                continue
            data = msg.get("bytes")
            if not data or len(data) != FRAME_BYTES:
                continue
            if not other_peer(room, me):
                continue                      # other side not connected yet; save compute
            done = seg.feed(data)
            if done:
                try:
                    me.queue.put_nowait(done)
                except asyncio.QueueFull:
                    pass                      # falling behind; drop rather than add lag
    finally:
        worker.cancel()
        if me in rooms.get(room, []):
            rooms[room].remove(me)
        if not rooms.get(room):
            rooms.pop(room, None)
        else:
            await notify(room)
        asyncio.create_task(grace_check(room, number))


WEB_DIR = Path(__file__).resolve().parent.parent / "web"
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
