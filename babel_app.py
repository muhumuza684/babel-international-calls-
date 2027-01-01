"""
Babel: live voice interpreter calling app, single file.
Built in Uganda by BrytMa Tech UG.

Run:   python babel_app.py
First run installs the packages, asks for your Groq key once, writes the web
files next to this script, downloads the Whisper model, then serves on :8000.
"""
import importlib
import os
import subprocess
import sys

_DEPS = {"fastapi": "fastapi", "uvicorn": "uvicorn[standard]", "faster_whisper": "faster-whisper",
         "openai": "openai", "edge_tts": "edge-tts", "webrtcvad": "webrtcvad-wheels",
         "scipy": "scipy", "numpy": "numpy", "dotenv": "python-dotenv", "pydantic": "pydantic", "pywebpush": "pywebpush"}
if os.environ.get("STT_BACKEND") == "groq":
    _DEPS.pop("faster_whisper", None)


def _ensure_deps():
    missing = []
    for mod, pkg in _DEPS.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print("Installing:", ", ".join(missing), flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        importlib.invalidate_caches()


_ensure_deps()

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
    LLM_KEY = input("Paste your Groq API key (gsk_...): ").strip()
    if not LLM_KEY:
        raise SystemExit("No key given.")
    with open(Path(__file__).with_name(".env"), "a", encoding="utf-8") as _f:
        _f.write(f"\nLLM_API_KEY={LLM_KEY}\n")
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


# ---------- embedded web app (written next to this script on every start) ----------
ASSETS = {
    "index.html": r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#24408F">
<link rel="manifest" href="/manifest.json">
<link rel="icon" href="/icon.svg" type="image/svg+xml">
<title>Babel · Built in Uganda by BrytMa Tech UG</title>
<style>
  :root { --navy:#24408F; --navy-d:#14224F; --navy-dd:#0C1737; --blue:#4589C0; --blue-d:#2F6DAE; --sky:#96D7D9; --yellow:#FCF003;
          --pink:#D61F7A; --pink-d:#B3135F; --pink-t:#FDE8F2; --bg:#F5F7FC; --card:#FFFFFF; --line:#E1E7F5; --ink:#101A3B; --mut:#52607F;
          --green:#12844A; --red:#C62832;
          --serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,"Songti SC","Noto Serif SC",serif;
          --sh1:0 1px 2px rgba(16,26,59,.05),0 8px 24px rgba(36,64,143,.07); --sh2:0 2px 4px rgba(16,26,59,.06),0 16px 40px rgba(36,64,143,.14); }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body { height: 100%; }
  body { margin: 0; background: var(--bg); color: var(--ink); line-height: 1.45;
    font-family: "Avenir Next", "Segoe UI Variable", "Segoe UI", "PingFang SC", "Noto Sans SC", "Microsoft YaHei", system-ui, sans-serif; }
  button { font: inherit; color: inherit; cursor: pointer; }
  input, select { font: inherit; color: inherit; }
  [hidden] { display: none !important; }
  button:focus-visible, input:focus-visible, select:focus-visible, a:focus-visible { outline: 3px solid var(--blue-d); outline-offset: 2px; }
  svg { width: 24px; height: 24px; fill: currentColor; flex: none; }
  .num { font-variant-numeric: tabular-nums; }
  .sr { position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0; border: 0; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
  ::placeholder { color: #5A6784; opacity: 1; }

  .screen { width: 100%; height: 100dvh; display: flex; flex-direction: column; background: var(--bg); padding-top: env(safe-area-inset-top); }
  .flag { display: inline-block; width: 28px; height: 17px; border-radius: 2px; flex: none;
    background: linear-gradient(to bottom, #000 0 16.66%, #FCDC04 0 33.33%, #D90000 0 50%, #000 0 66.66%, #FCDC04 0 83.33%, #D90000 0); }
  .made { display: flex; align-items: center; justify-content: center; gap: 10px; font-size: .88rem; color: var(--mut); padding: 16px 0 calc(16px + env(safe-area-inset-bottom)); }
  .brand { display: flex; align-items: center; gap: 10px; font-size: 1.3rem; font-weight: 800; letter-spacing: -.01em; color: #fff; }
  svg.mk { width: 44px; height: 28px; --m1: #fff; --m2: var(--pink); --m3: var(--yellow); }
  svg.art { display: block; width: 100%; height: auto; }

  /* onboarding: yellow field, navy ink, pink action */
  #onboard { overflow-y: auto; }
  .hero { position: relative; overflow: hidden; background: var(--yellow); color: var(--navy-d); padding: 22px 24px 74px; border-radius: 0 0 40px 40px; }
  .hero .brand { color: var(--navy-d); }
  .hero svg.mk { --m1: var(--navy); --m3: #fff; }
  .hero h1 { font-family: var(--serif); font-weight: 700; font-size: clamp(2rem, 8vw, 2.6rem); line-height: 1.04; letter-spacing: -.02em; margin: 24px 0 12px; max-width: 13ch; white-space: pre-line; }
  .hero .sub { margin: 0; font-size: 1.04rem; color: #1B2B66; max-width: 34ch; }
  .hero .art { position: absolute; right: 6px; top: 14px; width: 112px; }
  .hero .pts { display: none; }
  .obwrap { flex: 1 0 auto; padding: 0 16px 8px; }
  .ob { position: relative; z-index: 2; margin: -40px auto 0; max-width: 480px; background: var(--card); border-radius: 28px; padding: 24px 22px 18px; border: 1px solid var(--line); box-shadow: var(--sh2); }
  .note { margin: 0 0 14px; padding: 10px 12px; border-radius: 12px; background: var(--pink-t); color: var(--pink-d); font-weight: 600; }
  .field { display: block; margin: 0 0 16px; font-weight: 700; color: var(--navy-d); }
  .field input, .mini-in { display: block; width: 100%; margin: 8px 0; padding: 14px; min-height: 50px; font-weight: 400; font-size: 1rem; border: 1.5px solid var(--line); border-radius: 14px; background: var(--bg); color: var(--ink); transition: border-color .15s, box-shadow .15s, background .15s; }
  .field input:focus, .mini-in:focus { border-color: var(--navy); background: #fff; box-shadow: 0 0 0 4px rgba(69,137,192,.22); outline: none; }
  .label { font-weight: 700; margin: 0 0 6px; color: var(--navy-d); }
  .check { display: flex; gap: 12px; align-items: flex-start; margin: 14px 0 18px; line-height: 1.4; }
  .check input { width: 22px; height: 22px; margin-top: 1px; accent-color: var(--pink); flex: none; }
  .check small { display: block; color: var(--mut); }
  .check a { color: var(--navy); font-weight: 600; }
  .primary { width: 100%; padding: 16px; min-height: 54px; border: 0; border-radius: 16px; background: linear-gradient(180deg, #D61F7A, #BE186B); color: #fff; font-size: 1.08rem; font-weight: 800;
    box-shadow: 0 10px 24px rgba(214,31,122,.28), inset 0 1px 0 rgba(255,255,255,.22); transition: transform .12s, box-shadow .15s; }
  .primary:active { transform: translateY(1px); box-shadow: 0 4px 12px rgba(214,31,122,.3); }
  .ghostbtn { padding: 13px 14px; min-height: 48px; border-radius: 14px; border: 1.5px solid var(--navy); background: #fff; color: var(--navy); font-weight: 700; transition: background .15s; }
  .ghostbtn:active { background: var(--bg); }
  .lnk2 { background: none; border: 0; color: var(--navy); text-decoration: underline; font: inherit; font-weight: 600; padding: 10px; }

  /* home */
  .top { display: flex; align-items: center; justify-content: space-between; padding: 14px 18px; color: #fff; background: linear-gradient(135deg, var(--navy-d), var(--navy)); border-bottom: 2px solid var(--pink); }
  .hr { display: flex; align-items: center; gap: 12px; }
  .net { display: flex; align-items: center; gap: 6px; font-size: .84rem; color: #fff; }
  .net i { width: 9px; height: 9px; border-radius: 50%; background: rgba(255,255,255,.45); }
  .net.on i { background: #4ADE80; box-shadow: 0 0 0 3px rgba(74,222,128,.28); }
  .addbtn { border: 0; background: var(--yellow); color: var(--navy-d); border-radius: 999px; padding: 9px 18px; font-weight: 800; box-shadow: 0 0 0 1px rgba(20,34,79,.18); }
  .panel { flex: 1; overflow: auto; padding: 18px 16px 14px; display: flex; flex-direction: column; }
  .navbrand, .navfoot { display: none; }
  .tabs { display: grid; grid-template-columns: repeat(3, 1fr); background: #fff; border-top: 1px solid var(--line); padding-bottom: env(safe-area-inset-bottom); }
  .tabs button { position: relative; border: 0; background: none; padding: 11px 0 9px; display: flex; flex-direction: column; align-items: center; gap: 3px; font-size: .8rem; color: var(--mut); }
  .tabs button[aria-current="page"] { color: var(--navy); font-weight: 800; }
  .tabs button[aria-current="page"]::before { content: ""; position: absolute; top: 0; left: 28%; right: 28%; height: 3px; border-radius: 0 0 4px 4px; background: var(--pink); }

  #peopleList, #recentList, #reqBox { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 320px), 1fr)); gap: 12px; margin-bottom: 12px; }
  #peopleList:empty, #reqBox:empty { display: none; }
  .person, .rec { display: flex; align-items: center; gap: 12px; width: 100%; text-align: start; padding: 14px; margin: 0; background: var(--card); border: 1px solid var(--line); border-radius: 20px; box-shadow: var(--sh1); transition: box-shadow .18s, transform .18s; }
  @media (hover: hover) { .person:hover, .rec:hover { box-shadow: var(--sh2); transform: translateY(-1px); } }
  .av { width: 48px; height: 48px; border-radius: 50%; background: var(--navy); color: #fff; display: grid; place-items: center; font-weight: 800; font-size: 1.15rem; flex: none; position: relative; box-shadow: 0 0 0 3px #fff, 0 0 0 4px var(--line); }
  .person .av i { position: absolute; right: -2px; bottom: -2px; width: 14px; height: 14px; border-radius: 50%; background: #B8C2DA; border: 2px solid #fff; }
  .person .av i.on { background: #22A55B; }
  .grow { flex: 1; min-width: 0; }
  .person b, .rec b { display: block; overflow-wrap: anywhere; color: var(--ink); }
  .person small, .rec small { color: var(--mut); }
  .rec.missed b { color: var(--red); }
  .mini { border: 0; border-radius: 50%; width: 48px; height: 48px; display: grid; place-items: center; background: var(--green); color: #fff; box-shadow: 0 6px 14px rgba(18,132,74,.32); }
  .mini:disabled { background: #B8C2DA; box-shadow: none; }
  .mini svg { width: 22px; height: 22px; }
  .more { border: 0; background: none; font-size: 1.4rem; padding: 6px 8px; min-width: 44px; min-height: 44px; color: var(--mut); }
  .pill { border: 1.5px solid var(--navy); background: #fff; color: var(--navy); border-radius: 999px; padding: 9px 15px; font-weight: 700; }
  .pill.ok { background: var(--pink); border-color: var(--pink); color: #fff; }
  .sec { grid-column: 1 / -1; font-size: .8rem; font-weight: 800; letter-spacing: .05em; text-transform: uppercase; color: var(--pink-d); margin: 4px 2px 0; }
  .empty-note { margin: auto 0; padding: 24px 18px; text-align: center; white-space: pre-line; color: var(--mut); }
  .empty-note b { display: block; font-family: var(--serif); font-size: 1.6rem; color: var(--navy-d); margin: 14px 0 10px; font-weight: 700; letter-spacing: -.01em; }
  .empty-note p { margin: 0 0 20px; }
  .empty-note .primary { max-width: 320px; }
  .empty-note .art { width: min(260px, 70%); margin: 0 auto; }

  .card { background: var(--card); border: 1px solid var(--line); border-radius: 22px; padding: 18px; margin-bottom: 14px; box-shadow: var(--sh1); }
  .card .k { font-size: .8rem; font-weight: 800; letter-spacing: .05em; text-transform: uppercase; color: var(--pink-d); margin: 0 0 6px; }
  .mynum { font-family: var(--serif); font-size: 2.3rem; font-weight: 700; letter-spacing: .02em; margin: 0 0 12px; color: var(--navy); }
  .row { display: flex; gap: 10px; }
  .row .ghostbtn { flex: 1; }
  .card .ghostbtn { width: 100%; }
  .card .field { margin: 0 0 12px; }
  .hint { margin: 0 0 10px; color: var(--mut); font-size: .92rem; }
  .danger { border-color: var(--red); color: var(--red); width: 100%; margin: 4px 0 22px; }
  .kvr { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 10px 0; border-bottom: 1px solid var(--line); }
  .kvr span { color: var(--mut); } .kvr b { text-align: end; color: var(--ink); }

  /* call */
  #call { position: fixed; inset: 0; overflow: hidden; color: #fff; display: flex; flex-direction: column; align-items: center; justify-content: space-between;
    padding: calc(40px + env(safe-area-inset-top)) 24px calc(34px + env(safe-area-inset-bottom));
    background: linear-gradient(165deg, var(--navy-dd), var(--navy-d) 40%, var(--navy) 80%, #2C5AA8); }
  #call::before, #call::after { content: ""; position: absolute; border-radius: 50%; pointer-events: none; }
  #call::before { width: 70vmax; height: 70vmax; left: -28vmax; top: -30vmax; background: radial-gradient(circle, rgba(69,137,192,.38), transparent 62%); }
  #call::after { width: 60vmax; height: 60vmax; right: -24vmax; bottom: -26vmax; background: radial-gradient(circle, rgba(214,31,122,.42), transparent 62%); }
  #call > * { position: relative; z-index: 1; }
  #call button:focus-visible { outline-color: var(--yellow); }
  #cTop { font-size: 1.1rem; color: #E3EAFB; min-height: 1.5em; font-variant-numeric: tabular-nums; letter-spacing: .03em; }
  .who { display: flex; flex-direction: column; align-items: center; text-align: center; }
  .orb { width: clamp(168px, 30vmin, 250px); height: clamp(168px, 30vmin, 250px); border-radius: 50%; display: grid; place-items: center; font-size: clamp(4rem, 12vmin, 6.5rem); font-family: var(--serif); font-weight: 700; color: #fff;
    background: rgba(255,255,255,.14); box-shadow: 0 0 0 14px rgba(255,255,255,.06), 0 0 0 34px rgba(255,255,255,.035); transform: scale(var(--s, 1)); transition: background .2s, box-shadow .2s; }
  .orb.me { background: var(--yellow); color: var(--navy-d); box-shadow: 0 0 0 14px rgba(252,240,3,.26), 0 0 0 34px rgba(252,240,3,.1); }
  .orb.them { background: var(--pink); color: #fff; box-shadow: 0 0 0 14px rgba(214,31,122,.34), 0 0 0 34px rgba(214,31,122,.14); }
  #cName { font-size: clamp(1.7rem, 4vmin, 2.3rem); font-weight: 800; margin: 34px 0 4px; max-width: 16ch; overflow-wrap: anywhere; }
  #cNum { color: #C9EDEE; }
  #cYou { color: #D3DDF5; font-size: .9rem; margin-top: 6px; }
  #cNote { color: #DCE5FA; font-size: .8rem; margin-top: 4px; }
  #cHint { min-height: 2.8em; margin-top: 16px; max-width: 30ch; line-height: 1.4; }
  #cHint.err { color: #FFD2E6; font-weight: 700; }
  .chip { margin-top: 12px; border: 1px solid rgba(255,255,255,.55); background: rgba(255,255,255,.08); color: #fff; border-radius: 999px; padding: 9px 15px; font-size: .85rem; }
  #cFig { margin-top: 10px; padding: 9px 13px; border-radius: 14px; background: rgba(255,255,255,.16); max-width: 92%; font-size: .9rem; line-height: 1.4; }
  #cFig.warn { background: var(--yellow); color: var(--navy-d); }
  #cFig .chip { margin-top: 6px; }
  #cFig.warn .chip { border-color: var(--navy-d); color: var(--navy-d); background: transparent; }
  #cCap { margin-top: 10px; max-width: min(92%, 560px); font-size: 1.05rem; line-height: 1.45; text-align: start; }
  #cCap div { margin: 4px 0; }
  #typeRow { display: flex; gap: 8px; align-items: center; margin-top: 10px; width: min(92%, 520px); }
  #typeRow input { flex: 1; margin: 0; color: var(--ink); }
  .ctl { display: flex; gap: 34px; align-items: flex-start; }
  .ctl > div { display: flex; flex-direction: column; align-items: center; gap: 8px; font-size: .85rem; color: #E3EAFB; }
  .round { width: 70px; height: 70px; border-radius: 50%; border: 0; display: grid; place-items: center; background: rgba(255,255,255,.18); color: #fff; transition: transform .12s, background .15s; }
  .round:active { transform: scale(.96); }
  .round[aria-pressed="true"] { background: #fff; color: var(--navy-d); }
  .round.red { background: var(--red); box-shadow: 0 8px 20px rgba(198,40,50,.4); } .round.green { background: var(--green); box-shadow: 0 8px 20px rgba(18,132,74,.4); }
  .round.red svg { transform: rotate(135deg); }
  .round svg { width: 30px; height: 30px; }

  /* dialogs and toast */
  .sheet { position: fixed; inset: 0; background: rgba(12,23,55,.56); display: flex; align-items: flex-end; justify-content: center; z-index: 5; }
  .sheetbox { background: var(--card); width: 100%; max-width: 480px; border-radius: 28px 28px 0 0; padding: 14px 22px calc(24px + env(safe-area-inset-bottom)); display: flex; flex-direction: column; gap: 12px; }
  .sheetbox::before { content: ""; align-self: center; width: 44px; height: 5px; border-radius: 3px; background: var(--line); margin-bottom: 4px; }
  .sheetbox h2 { margin: 0 0 4px; font-family: var(--serif); font-size: 1.5rem; color: var(--navy-d); }
  .sheetbox .field { margin: 6px 0 0; }
  #summary .sheetbox { max-height: 88dvh; overflow: auto; }
  #toast { position: fixed; left: 50%; top: calc(14px + env(safe-area-inset-top)); transform: translateX(-50%); background: var(--navy-dd); color: #fff; padding: 12px 18px; border-radius: 14px; font-weight: 700; z-index: 10; max-width: 90vw; text-align: center; box-shadow: 0 10px 30px rgba(12,23,55,.34); border-bottom: 3px solid var(--pink); }

  /* tablets and up: centred modals, roomier call controls */
  @media (min-width: 700px) {
    .sheet { align-items: center; }
    .sheetbox { border-radius: 28px; padding: 28px; }
    .sheetbox::before { display: none; }
    .ctl { gap: 48px; }
  }

  /* laptops and desktops: use the whole screen */
  @media (min-width: 900px) {
    .screen { padding-top: 0; }
    #onboard { display: grid; grid-template-columns: minmax(440px, 1.15fr) minmax(420px, 1fr); grid-template-rows: 1fr auto; grid-template-areas: "hero form" "hero made"; overflow: hidden; }
    .hero { grid-area: hero; border-radius: 0 56px 56px 0; display: flex; flex-direction: column; justify-content: center; padding: 56px clamp(36px, 6vw, 104px); }
    .hero .brand { position: absolute; top: 36px; left: clamp(36px, 6vw, 104px); }
    .hero h1 { font-size: clamp(2.8rem, 4.6vw, 4.6rem); max-width: 12ch; margin: 0 0 18px; }
    .hero .sub { font-size: 1.2rem; max-width: 30ch; }
    .hero .art { position: static; width: min(440px, 72%); margin: 34px 0 0; }
    .hero .pts { display: flex; flex-wrap: wrap; gap: 10px; margin: 28px 0 0; padding: 0; list-style: none; }
    .hero .pts li { display: flex; align-items: center; gap: 8px; background: rgba(255,255,255,.72); border: 1px solid rgba(20,34,79,.14); border-radius: 999px; padding: 8px 14px; font-weight: 600; font-size: .95rem; color: var(--navy-d); }
    .hero .pts li::before { content: ""; width: 8px; height: 8px; border-radius: 50%; background: var(--pink); }
    .obwrap { grid-area: form; display: flex; align-items: center; justify-content: center; overflow: auto; padding: 32px; }
    .ob { margin: 0; width: 100%; max-width: 440px; }
    #onboard .made { grid-area: made; }

    #home { display: grid; grid-template-columns: 264px 1fr; grid-template-rows: auto 1fr; grid-template-areas: "nav top" "nav main"; }
    #home .top { grid-area: top; background: transparent; color: var(--ink); border-bottom: 0; padding: 28px 36px 6px; }
    #home .top .brand { display: none; }
    #home .top h1.sr { position: static; width: auto; height: auto; margin: 0; overflow: visible; clip: auto; white-space: normal; font-family: var(--serif); font-size: 2.3rem; font-weight: 700; letter-spacing: -.02em; color: var(--navy-d); }
    .net { color: var(--mut); } .net i { background: #B8C2DA; } .net.on i { background: #22A55B; box-shadow: 0 0 0 3px rgba(34,165,91,.22); }
    #home .panel { grid-area: main; padding: 12px 36px 36px; }
    #home .panel > * { max-width: 1120px; }
    .tabs { grid-area: nav; display: flex; flex-direction: column; gap: 6px; padding: 26px 14px 18px; border: 0; background: linear-gradient(180deg, var(--navy-d), var(--navy-dd)); color: #fff; }
    .navbrand { display: flex; align-items: center; gap: 10px; font-size: 1.4rem; font-weight: 800; padding: 4px 12px 26px; color: #fff; }
    .navfoot { display: flex; align-items: center; gap: 10px; margin-top: auto; padding: 14px 12px 0; font-size: .82rem; color: #B9C6EA; }
    .tabs button { flex-direction: row; justify-content: flex-start; gap: 14px; padding: 13px 16px; border-radius: 14px; font-size: 1rem; color: #D3DCF5; transition: background .15s; }
    .tabs button:hover { background: rgba(255,255,255,.07); }
    .tabs button[aria-current="page"] { background: rgba(255,255,255,.13); color: #fff; }
    .tabs button[aria-current="page"]::before { top: 24%; bottom: 24%; left: 0; right: auto; width: 4px; height: auto; border-radius: 0 4px 4px 0; }
    #p-me { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; align-content: start; }
    #p-me .card { margin: 0; }
    #p-me .danger, #p-me .made { grid-column: 1 / -1; }
    .empty-note .art { width: min(320px, 60%); }
  }
  @media (min-width: 900px) and (max-height: 700px) {
    .hero h1 { font-size: clamp(2.2rem, 3.6vw, 3rem); }
    .hero .art { width: min(280px, 52%); margin-top: 18px; }
    .hero .pts { display: none; }
    .empty-note { padding: 8px 18px; }
    .empty-note .art { width: 140px; }
    .empty-note b { margin: 6px 0; font-size: 1.35rem; }
    .empty-note p { margin: 0 0 12px; }
  }

  .wide { width: 100%; margin: 0 0 14px; }
  .helpbtn { border: 1.5px solid rgba(255,255,255,.7); background: transparent; color: #fff; border-radius: 999px; padding: 8px 14px; font-weight: 700; }
  #guide { position: fixed; z-index: 8; left: 50%; transform: translateX(-50%); bottom: calc(76px + env(safe-area-inset-bottom)); width: min(92vw, 560px);
    background: var(--navy-dd); color: #fff; border-radius: 20px; padding: 16px 18px; box-shadow: 0 16px 40px rgba(12,23,55,.38); border-left: 5px solid var(--pink); }
  #guide p { margin: 0 0 10px; font-size: 1.05rem; line-height: 1.45; }
  #guide .gbtns { display: flex; gap: 8px; flex-wrap: wrap; }
  #guide .chip { margin: 0; }
  @media (min-width: 900px) { .helpbtn { border-color: var(--navy); color: var(--navy); } #guide { bottom: 24px; left: calc(50% + 132px); } }

  /* user settings: high contrast and reduced motion */
  html[data-contrast="high"] { --bg: #fff; --card: #fff; --ink: #000; --mut: #000; --navy: #0A1F66; --navy-d: #000; --navy-dd: #000; --pink: #8f0f4d; --pink-d: #6b0037; --pink-t: #fff; --line: #000; --green: #0b6b34; --red: #8f0f08; }
  html[data-contrast="high"] * { opacity: 1 !important; }
  html[data-contrast="high"] .orb { outline: 3px solid #fff; }
  html[data-motion="reduce"] *, html[data-motion="reduce"] *::before, html[data-motion="reduce"] *::after { transition: none !important; animation: none !important; }
</style>
</head>
<body>
<svg style="position:absolute;width:0;height:0" aria-hidden="true" focusable="false">
  <symbol id="mkSym" viewBox="0 0 44 28"><clipPath id="mkClip"><circle cx="14" cy="14" r="12"/></clipPath>
    <circle cx="14" cy="14" r="12" style="fill:var(--m1)"/><circle cx="30" cy="14" r="12" style="fill:var(--m2)"/>
    <circle cx="30" cy="14" r="12" style="fill:var(--m3)" clip-path="url(#mkClip)"/></symbol>
  <symbol id="artSym" viewBox="0 0 320 220"><clipPath id="artClip"><circle cx="128" cy="110" r="84"/></clipPath>
    <circle cx="128" cy="110" r="84" style="fill:#24408F"/><circle cx="192" cy="110" r="84" style="fill:#D61F7A"/>
    <circle cx="192" cy="110" r="84" style="fill:#fff" clip-path="url(#artClip)"/>
    <g style="fill:#24408F"><rect x="133" y="94" width="8" height="32" rx="4"/><rect x="145" y="76" width="8" height="68" rx="4"/><rect x="157" y="62" width="8" height="96" rx="4"/><rect x="169" y="76" width="8" height="68" rx="4"/><rect x="181" y="94" width="8" height="32" rx="4"/></g>
    <circle cx="292" cy="40" r="8" style="fill:#96D7D9"/><circle cx="300" cy="70" r="12" style="fill:#4589C0"/><circle cx="288" cy="108" r="16" style="fill:#24408F"/></symbol>
</svg>


<section id="onboard" class="screen" hidden>
  <div class="hero">
    <div class="brand"><svg class="mk" viewBox="0 0 44 28" aria-hidden="true"><use href="#mkSym"/></svg>Babel</div>
    <svg class="art" viewBox="0 0 320 220" aria-hidden="true"><use href="#artSym"/></svg>
    <h1 data-i="tagline"></h1>
    <p class="sub" data-i="tagSub"></p>
    <ul class="pts"><li data-i="pt1"></li><li data-i="pt2"></li><li data-i="pt3"></li></ul>
  </div>
  <div class="obwrap"><div class="ob">
    <button class="ghostbtn wide" id="guideBtn" type="button" data-i="g_btn"></button>
    <p class="note" id="invBanner" data-i="invited" hidden></p>
    <label class="field"><span data-i="yourName"></span>
      <input id="name" maxlength="30" autocomplete="given-name">
    </label>
    <p class="label" id="iSpeakLbl" data-i="iSpeak"></p>
    <select class="mini-in langsel" aria-labelledby="iSpeakLbl"></select>
    <label class="check"><input type="checkbox" id="agree"><span><span data-i="agreeA"></span> <a href="/terms.html" target="_blank" data-i="terms"></a> <span data-i="agreeB"></span> <a href="/privacy.html" target="_blank" data-i="privacy"></a></span></label>
    <button class="primary" id="register" type="button" data-i="getNumber"></button>
    <p style="text-align:center;margin:6px 0 0"><button type="button" class="lnk2" id="haveAcct" data-i="haveAcct"></button></p>
    <div id="restoreBox" hidden>
      <input class="mini-in" id="rNum" inputmode="numeric" data-ph="numberLbl">
      <input class="mini-in" id="rCode" data-ph="codeLbl">
      <button class="ghostbtn" id="restoreBtn" type="button" data-i="restoreBtn"></button>
    </div>
  </div></div>
  <div class="made"><span class="flag"></span><span data-i="made"></span></div>
</section>

<section id="home" class="screen" hidden>
  <header class="top">
    <h1 class="sr" id="pageTitle"></h1><div class="brand"><svg class="mk" viewBox="0 0 44 28" aria-hidden="true"><use href="#mkSym"/></svg>Babel</div>
    <div class="hr"><button class="helpbtn" id="helpBtn" type="button" data-i="g_help"></button><div class="net" id="net"><i></i><span id="netText"></span></div><button class="addbtn" id="addOpen" type="button" data-i="add"></button></div>
  </header>

  <div class="panel" id="p-people">
    <div id="reqBox"></div>
    <div id="peopleList"></div>
    <div class="empty-note" id="noPeople">
      <svg class="art" viewBox="0 0 320 220" aria-hidden="true"><use href="#artSym"/></svg>
      <b data-i="emptyTitle"></b>
      <p data-i="emptySteps"></p>
      <button class="primary" id="emptyShare" type="button" data-i="shareLink"></button>
    </div>
  </div>

  <div class="panel" id="p-recents" hidden>
    <p class="empty-note" id="noRecents" data-i="noRecents"></p>
    <div id="recentList"></div>
  </div>

  <div class="panel" id="p-me" hidden>
    <div class="card">
      <p class="k" data-i="myNumber"></p>
      <p class="mynum num" id="myNumber"></p>
      <div class="row">
        <button class="ghostbtn" id="copyNum" type="button" data-i="copy"></button>
        <button class="ghostbtn" id="shareNum" type="button" data-i="share"></button>
      </div>
    </div>
    <div class="card">
      <label class="field"><span data-i="yourName"></span><input id="myName" maxlength="30"></label>
      <p class="label" id="langLbl" data-i="language"></p>
      <select class="mini-in langsel" aria-labelledby="langLbl"></select>
      <label class="check"><input type="checkbox" id="hp"><span><span data-i="hp"></span><small data-i="hpHelp"></small></span></label>
    </div>
    <div class="card"><p class="k" data-i="minLeft"></p><p class="mynum num" id="credits">–</p><p class="hint" id="payInfo"></p><p class="hint" data-i="privacyNote"></p>
      <input class="mini-in" id="topupRef" data-ph="topupPh" maxlength="80">
      <button class="ghostbtn" id="topupBtn" type="button" data-i="topupBtn"></button>
    </div>
    <div class="card"><p class="k" data-i="a11yTitle"></p>
      <label class="field"><span data-i="a11yText"></span><select class="mini-in" id="aTxt"><option value="1"></option><option value="2"></option><option value="3"></option></select></label>
      <label class="check"><input type="checkbox" id="aHc"><span data-i="a11yContrast"></span></label>
      <label class="check"><input type="checkbox" id="aMo"><span data-i="a11yMotion"></span></label>
      <label class="check"><input type="checkbox" id="aCap"><span data-i="aCap"></span></label>
      <label class="check"><input type="checkbox" id="aAuto"><span data-i="aAuto"></span></label>
      <label class="check"><input type="checkbox" id="aVoice"><span data-i="aVoice"></span></label>
      <p class="hint" data-i="vcHint"></p></div>
    <div class="card"><p class="k" data-i="glossTitle"></p><p class="hint" data-i="glossHelp"></p><div id="glossList"></div>
      <input class="mini-in" id="gTerm" data-ph="glossTerm"><input class="mini-in" id="gHint" data-ph="glossHint"><button class="ghostbtn" id="gAdd" type="button" data-i="glossAdd"></button></div>
    <div class="card"><p class="k" data-i="pushTitle"></p><p class="hint" data-i="pushHelp"></p>
      <button class="ghostbtn" id="pushBtn" type="button"></button></div>
    <div class="card"><p class="k" data-i="recTitle"></p><p class="mynum num" id="recCode" style="font-size:1.5rem"></p>
      <button class="ghostbtn" id="recBtn" type="button" data-i="recShow"></button><p class="hint" data-i="recHint"></p></div>
    <button class="ghostbtn danger" id="delBtn" type="button" data-i="delAcct"></button>
    <div class="made"><span class="flag"></span><span data-i="made"></span></div>
  </div>

  <nav class="tabs" aria-label="Babel"><div class="navbrand" aria-hidden="true"><svg class="mk" viewBox="0 0 44 28"><use href="#mkSym"/></svg>Babel</div>
    <button type="button" data-tab="people"><svg viewBox="0 0 24 24"><path d="M16 11c1.66 0 2.99-1.34 2.99-3S17.66 5 16 5c-1.66 0-3 1.34-3 3s1.34 3 3 3zm-8 0c1.66 0 2.99-1.34 2.99-3S9.66 5 8 5C6.34 5 5 6.34 5 8s1.34 3 3 3zm0 2c-2.33 0-7 1.17-7 3.5V19h14v-2.5c0-2.33-4.67-3.5-7-3.5zm8 0c-.29 0-.62.02-.97.05 1.16.84 1.97 1.97 1.97 3.45V19h6v-2.5c0-2.33-4.67-3.5-7-3.5z"/></svg><span data-i="tabPeople"></span></button>
    <button type="button" data-tab="recents"><svg viewBox="0 0 24 24"><path d="M13 3c-4.97 0-9 4.03-9 9H1l3.89 3.89.07.14L9 12H6c0-3.87 3.13-7 7-7s7 3.13 7 7-3.13 7-7 7c-1.93 0-3.68-.79-4.94-2.06l-1.42 1.42C8.27 19.99 10.51 21 13 21c4.97 0 9-4.03 9-9s-4.03-9-9-9zm-1 5v5l4.28 2.54.72-1.21-3.5-2.08V8H12z"/></svg><span data-i="tabRecents"></span></button>
    <button type="button" data-tab="me"><svg viewBox="0 0 24 24"><path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z"/></svg><span data-i="tabMe"></span></button>
  <div class="navfoot" aria-hidden="true"><span class="flag"></span><span data-i="made"></span></div></nav>
</section>

<section id="sheet" class="sheet" role="dialog" aria-modal="true" aria-labelledby="sheetT" hidden>
  <div class="sheetbox">
    <h2 id="sheetT" data-i="addTitle"></h2>
    <button class="primary" id="shareLink" type="button" data-i="shareLink"></button>
    <p class="hint" data-i="shareHint"></p>
    <label class="field"><span data-i="byNumber"></span><input id="addNum" inputmode="numeric" maxlength="9" placeholder="0000 0000"></label>
    <button class="ghostbtn" id="sendReq" type="button" data-i="sendReq"></button>
    <button class="ghostbtn" id="closeSheet" type="button" data-i="close"></button>
  </div>
</section>

<section id="summary" class="sheet" role="dialog" aria-modal="true" aria-labelledby="sumT" hidden>
  <div class="sheetbox">
    <h2 id="sumT"></h2><p class="hint" id="sumWith"></p>
    <div id="sumRows"></div><div id="sumOpen"></div><p class="hint" id="sumStat"></p>
    <button class="primary" id="sumConfirm" type="button"></button>
    <button class="ghostbtn" id="sumClose" type="button"></button>
  </div>
</section>

<section id="call" role="dialog" aria-modal="true" aria-labelledby="cName" hidden>
  <div id="cTop"></div>
  <div class="who">
    <div class="orb" id="orb" aria-hidden="true"><span id="cAvatar"></span></div>
    <div id="cName"></div>
    <div id="cNum" class="num"></div>
    <div id="cYou"></div>
    <div id="cNote"></div>
    <div id="cHint" role="status"></div>
    <div id="cFig" hidden aria-live="polite"></div>
    <button type="button" class="chip" id="hpChip"></button>
    <button type="button" class="chip" id="capChip" hidden></button> <button type="button" class="chip" id="typeChip" hidden></button>
    <div id="cCap" aria-live="polite" hidden></div>
    <div id="typeRow" hidden><input class="mini-in" id="tIn" autocomplete="off"><button type="button" class="chip" id="tSend"></button></div>
  </div>
  <div>
    <div class="ctl" id="incomingBtns">
      <div><button class="round red" id="declineBtn" type="button" aria-label="Decline"><svg viewBox="0 0 24 24"><path d="M6.6 10.8c1.4 2.8 3.8 5.1 6.6 6.6l2.2-2.2c.3-.3.7-.4 1-.2 1.1.4 2.3.6 3.6.6.6 0 1 .4 1 1V20c0 .6-.4 1-1 1C10.6 21 3 13.4 3 4c0-.6.4-1 1-1h3.5c.6 0 1 .4 1 1 0 1.3.2 2.5.6 3.6.1.3 0 .7-.2 1L6.6 10.8z"/></svg></button><span data-i="decline"></span></div>
      <div><button class="round green" id="acceptBtn" type="button" aria-label="Accept"><svg viewBox="0 0 24 24"><path d="M6.6 10.8c1.4 2.8 3.8 5.1 6.6 6.6l2.2-2.2c.3-.3.7-.4 1-.2 1.1.4 2.3.6 3.6.6.6 0 1 .4 1 1V20c0 .6-.4 1-1 1C10.6 21 3 13.4 3 4c0-.6.4-1 1-1h3.5c.6 0 1 .4 1 1 0 1.3.2 2.5.6 3.6.1.3 0 .7-.2 1L6.6 10.8z"/></svg></button><span data-i="accept"></span></div>
    </div>
    <div class="ctl" id="activeBtns">
      <div><button class="round" id="mute" type="button" aria-pressed="false" aria-label="Mute"><svg viewBox="0 0 24 24"><path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm5.3-3c0 3-2.54 5.1-5.3 5.1S6.7 14 6.7 11H5c0 3.41 2.72 6.23 6 6.72V21h2v-3.28c3.28-.48 6-3.3 6-6.72h-1.7z"/></svg></button><span data-i="mute"></span></div>
      <div><button class="round" id="replay" type="button" aria-label="Replay"><svg viewBox="0 0 24 24"><path d="M12 5V1L7 6l5 5V7c3.31 0 6 2.69 6 6s-2.69 6-6 6-6-2.69-6-6H4c0 4.42 3.58 8 8 8s8-3.58 8-8-3.58-8-8-8z"/></svg></button><span data-i="replay"></span></div>
      <div><button class="round red" id="endBtn" type="button" aria-label="End"><svg viewBox="0 0 24 24"><path d="M6.6 10.8c1.4 2.8 3.8 5.1 6.6 6.6l2.2-2.2c.3-.3.7-.4 1-.2 1.1.4 2.3.6 3.6.6.6 0 1 .4 1 1V20c0 .6-.4 1-1 1C10.6 21 3 13.4 3 4c0-.6.4-1 1-1h3.5c.6 0 1 .4 1 1 0 1.3.2 2.5.6 3.6.1.3 0 .7-.2 1L6.6 10.8z"/></svg></button><span data-i="end"></span></div>
    </div>
  </div>
</section>

<div id="sr" class="sr" role="status" aria-live="assertive" aria-atomic="true"></div>
<div id="guide" role="region" aria-label="Guide" aria-live="polite" hidden>
  <p id="gText"></p>
  <div class="gbtns"><button type="button" class="chip" id="gRepeat" data-i="g_repeat"></button><button type="button" class="chip" id="gNext" data-i="g_next"></button><button type="button" class="chip" id="gStop" data-i="g_stop"></button></div>
</div>
<div id="toast" role="status" hidden></div>

<script>
const T = {
  en: {
    tagline: "Call anyone.\nEach hears their own language.",
    tagSub: "Live voice calls across languages, interpreted as you speak.",
    yourName: "Your name", iSpeak: "I speak", getNumber: "Get my number",
    made: "Built in Uganda by BrytMa Tech UG",
    tabKeypad: "Keypad", tabRecents: "Recents", tabMe: "Me",
    online: "Online", offline: "Connecting…", dialHint: "Enter a number",
    noRecents: "No calls yet. Open the keypad and dial a number.",
    myNumber: "My number", copy: "Copy number", share: "Share number", copied: "Number copied",
    language: "Language", hp: "I'm wearing headphones",
    hpHelp: "Without headphones, your mic pauses while the other person's translation plays.",
    calling: "Calling…", incoming: "Incoming call", connecting: "Connecting…",
    accept: "Accept", decline: "Decline", end: "End", mute: "Mute", replay: "Replay",
    ready: "Connected. Just talk.", unclear: "Didn't catch that. Please repeat.", reconnecting: "Reconnecting…",
    micErr: "Microphone blocked. Allow microphone access and try again.", failed: "Call failed.",
    u_unknown: "That number isn't registered.", u_offline: "They're offline right now.",
    u_busy: "They're on another call.", u_self: "That's your own number.",
    e_declined: "Call declined.", e_no_answer: "No answer.", e_cancelled: "Call cancelled.", e_hangup: "Call ended.",
    e_connection_lost: "Call dropped.", e_offline: "They went offline.", ended: "Call ended.",
    dirOut: "Outgoing", dirIn: "Incoming", dirMissed: "Missed", dirDeclined: "Declined",
    shareText: "Call me on Babel. My number:", speaks: "",
    add: "Add", tabPeople: "People", requests: "Requests", wants: "wants to connect", pending: "Request sent",
    onlineSub: "Online", offlineSub: "Offline", emptyTitle: "Connect with someone first",
    emptySteps: "1. Send them your invite link.\n2. They join and you're connected.\n3. Tap the green button to call.",
    shareLink: "Send my invite link", shareHint: "They open the link, join, and you're connected right away.",
    addTitle: "Add a person", byNumber: "Or add by their number", sendReq: "Send request", close: "Close", call: "Call", remove: "Remove",
    invited: "You were invited. You'll be connected as soon as you join.", addFirst: "Add them from the People tab first.",
    connectedWith: "Connected with", requested: "Request sent.", a_unknown: "That number isn't registered.",
    a_self: "That's your own number.", a_already: "Already in your people.", a_pending: "Request already sent.",
    a_bad_code: "That invite link isn't valid.", u_not_contact: "Add them first.",
    shareText2: "Talk to me on Babel. Calls are translated live:",
    youSpeak: "You speak", hpOn: "Headphones: on", hpOff: "Headphones: off · tap if you have them on", unmute: "Unmute",
    translating: "Translating…", delivered: "Delivered to {n} in {l}", hearing: "Hearing {n} in {l}",
    sumTitle: "Call summary", sumWith: "with {n} · {m} min", sumOpen: "Still open", sumNone: "No business terms were mentioned.",
    sumConfirm: "Confirm", sumYou: "You confirmed", sumThey: "{n} confirmed", sumWait: "Waiting for {n} to confirm", sumClose: "Close",
    sumView: "Summary", minLeft: "Minutes left", callNote: "A summary of key terms is written after the call.",
    privacyNote: "After each call Babel writes a short summary of the key terms. Audio is never stored. Whoever places a call pays; receiving is free.",
    u_no_credits: "No minutes left. See Me for how to top up.",
    agreeA: "I agree to the", terms: "Terms", agreeB: "and", privacy: "Privacy Policy", needAgree: "Please accept the Terms and Privacy Policy.",
    haveAcct: "I already have an account", numberLbl: "Your number", codeLbl: "Recovery code", restoreBtn: "Restore", restoreFail: "Wrong number or recovery code.",
    recTitle: "Recovery code", recShow: "Show or hide", recHint: "Keep it safe. It restores your number and minutes on a new phone or after clearing the browser.",
    pushTitle: "Call notifications", pushHelp: "Get a notification when someone calls while Babel is closed.", pushBtn: "Turn on call notifications",
    pushOn: "Call notifications are on", pushDenied: "Notifications are blocked in your browser settings.",
    pushNo: "This browser can't do notifications. On iPhone, tap Share, then Add to Home Screen, and open Babel from the icon.",
    topupBtn: "I've paid", topupPh: "Payment reference", topupSent: "Received. Minutes are added after we confirm your payment.",
    delAcct: "Delete my account", delConfirm: "Delete your account, contacts and summaries? This cannot be undone.", blockAsk: "Also block this person?",
    trFail: "Translation is unavailable right now. Please say it again.",
    pt1: "Live voice interpretation", pt2: "Captions and typing", pt3: "Hands-free options",
    g_btn: "Guide me by voice", g_help: "Help", g_repeat: "Repeat", g_next: "Next", g_stop: "Stop",
    g_welcome: "Welcome to Babel. I will help you set up. You can speak your answers or type them. Your voice answers are processed by your browser's speech service. Say stop at any time.",
    g_askLang: "Which language do you speak? For example English, Chinese, Kiswahili or French.", g_langSet: "Language set to {l}.",
    g_langRetry: "I did not catch a language. Please say it again.", g_askName: "What is your name?", g_nameAgain: "Please say your name again.",
    g_confirmName: "I heard {n}. Say yes to keep it, or say your name again.",
    g_askConsent: "To continue you must agree to the Terms and Privacy Policy. In short: your calls are not recorded, short summaries of key terms are kept until you delete your account, and translations can contain mistakes. Do you agree? Say yes or no.",
    g_consentNo: "No problem. You can read the Terms on the screen and tick the box when you are ready.", g_creating: "Thank you. Creating your number now.",
    g_fallback: "I could not hear you. Please type your answer in the highlighted box.", g_stopped: "Guide stopped. Press Help any time to start again.",
    g_noListen: "Your browser cannot listen. You can change these settings later in Me.",
    g_t1: "This is the People page. People you connect with appear here, with a green button to call them.",
    g_t2: "To add someone, send them your invite link. Say yes to share it now, or no to skip.",
    g_t3: "Voice commands let you say call, then a name, to start a call. Do you want to turn them on? Say yes or no.",
    g_t4: "Live captions show the words on screen during calls. Do you want captions on? Say yes or no.",
    g_t5: "Auto answer picks up calls from your contacts after three seconds. Do you want it on? Say yes or no.",
    g_t6: "You are all set. Say help on this page, or press Help, to hear this again.",
    e429: "Too many sign-ups from this network. Please try again in an hour.", e500: "The server had a problem. Please try again.", e503: "Babel is full right now. Please try later.", eNet: "Cannot reach Babel. Check your connection and try again.",
    figSent: "{n} heard:", figHeard: "{n} said:", figWarn: "The numbers may not match. Please confirm out loud.",
    figWrong: "Numbers not right", figSentWrong: "Sent", figRepeat: "{n} says the numbers aren't right. Please say them again slowly.",
    glossTitle: "My glossary", glossHelp: "Add product names, brands and trade terms so Babel keeps them correct when you speak. Leave the meaning empty to keep a term unchanged.",
    glossTerm: "Term (as you say it)", glossHint: "Meaning or how to translate it (optional)", glossAdd: "Add term", glossKeep: "keep as is",
    a11yTitle: "Display and accessibility", a11yText: "Text size", a11yNormal: "Normal", a11yLarge: "Large", a11yXL: "Extra large", a11yContrast: "High contrast", a11yMotion: "Reduce motion",
    aCap: "Live captions", aAuto: "Answer calls from my contacts automatically", aVoice: "Voice commands (beta)",
    vcHint: "Voice commands use your browser's speech service (in Chrome, Google's) to hear commands while you are NOT on a call. Calls are never sent to it. During a call, say “Babel hang up”, “Babel pause”, “Babel resume”, “Babel repeat”, “Babel captions on”.",
    capOn: "Captions: on", capOff: "Captions: off", capYou: "You", typeChip: "Type instead of speaking", typePh: "Type what you want to say", typeSend: "Send",
    vcNo: "Voice commands need Chrome or Edge and are not available for this language.", vcPaused: "Paused. Say “Babel resume” to continue.",
    vcResumed: "Resumed.", vcCapOn: "Captions on.", vcCapOff: "Captions off.", autoIn: "Answering automatically in 3 seconds…",
    vcNoContact: "No contact named {n}.", vcOffline: "{n} is offline.", vcCalling: "Calling {n}."
  },
  zh: {
    tagline: "打给任何人。\n各说各的语言。",
    tagSub: "跨语言实时语音通话，边说边译。",
    yourName: "你的名字", iSpeak: "我说", getNumber: "获取我的号码",
    made: "乌干达制造 · BrytMa Tech UG",
    tabKeypad: "拨号", tabRecents: "最近通话", tabMe: "我",
    online: "在线", offline: "连接中…", dialHint: "输入号码",
    noRecents: "暂无通话。打开拨号盘输入号码。",
    myNumber: "我的号码", copy: "复制号码", share: "分享号码", copied: "已复制号码",
    language: "语言", hp: "我戴着耳机",
    hpHelp: "不戴耳机时，播放对方的译音期间麦克风会暂停。",
    calling: "正在呼叫…", incoming: "来电", connecting: "连接中…",
    accept: "接听", decline: "拒绝", end: "挂断", mute: "静音", replay: "重播",
    ready: "已连接，请直接说话。", unclear: "没听清，请再说一遍。", reconnecting: "正在重连…",
    micErr: "麦克风被阻止。请允许使用麦克风后重试。", failed: "呼叫失败。",
    u_unknown: "该号码未注册。", u_offline: "对方当前不在线。",
    u_busy: "对方正在通话中。", u_self: "这是你自己的号码。",
    e_declined: "对方已拒绝。", e_no_answer: "无人接听。", e_cancelled: "呼叫已取消。", e_hangup: "通话结束。",
    e_connection_lost: "通话中断。", e_offline: "对方已离线。", ended: "通话结束。",
    dirOut: "呼出", dirIn: "呼入", dirMissed: "未接", dirDeclined: "已拒绝",
    shareText: "用 Babel 打给我，我的号码：", speaks: "",
    add: "添加", tabPeople: "联系人", requests: "联系请求", wants: "想与你联系", pending: "已发送请求",
    onlineSub: "在线", offlineSub: "离线", emptyTitle: "先与对方建立联系",
    emptySteps: "1. 把邀请链接发给对方。\n2. 对方加入后即互相连接。\n3. 点绿色按钮拨打。",
    shareLink: "发送我的邀请链接", shareHint: "对方打开链接并加入后，你们立即建立联系。",
    addTitle: "添加联系人", byNumber: "或输入对方号码添加", sendReq: "发送请求", close: "关闭", call: "拨打", remove: "删除",
    invited: "你收到了邀请。加入后将自动建立联系。", addFirst: "请先在联系人页添加对方。",
    connectedWith: "已与以下联系人建立联系：", requested: "请求已发送。", a_unknown: "该号码未注册。",
    a_self: "这是你自己的号码。", a_already: "已在你的联系人中。", a_pending: "已发送过请求。",
    a_bad_code: "邀请链接无效。", u_not_contact: "请先添加对方。",
    shareText2: "在 Babel 上联系我，通话实时翻译：",
    youSpeak: "你说", hpOn: "耳机：已开启", hpOff: "耳机：未开启 · 戴着耳机请点此", unmute: "取消静音",
    translating: "翻译中…", delivered: "已用{l}传达给 {n}", hearing: "正在听 {n}（{l}）",
    sumTitle: "通话摘要", sumWith: "与 {n} · {m} 分钟", sumOpen: "尚未确定", sumNone: "通话中未提到商业条款。",
    sumConfirm: "确认", sumYou: "你已确认", sumThey: "{n} 已确认", sumWait: "等待 {n} 确认", sumClose: "关闭",
    sumView: "摘要", minLeft: "剩余分钟", callNote: "通话后会生成关键条款摘要。",
    privacyNote: "每次通话后，Babel 会写一份关键条款摘要。音频不会被保存。拨出电话的一方付费，接听免费。",
    u_no_credits: "分钟已用完。请在“我”页查看充值方式。",
    agreeA: "我同意", terms: "服务条款", agreeB: "和", privacy: "隐私政策", needAgree: "请先同意服务条款和隐私政策。",
    haveAcct: "我已有账号", numberLbl: "你的号码", codeLbl: "恢复码", restoreBtn: "恢复", restoreFail: "号码或恢复码不正确。",
    recTitle: "恢复码", recShow: "显示或隐藏", recHint: "请妥善保管。换手机或清除浏览器数据后，可用它恢复号码和分钟数。",
    pushTitle: "来电通知", pushHelp: "Babel 关闭时有人来电，你也会收到通知。", pushBtn: "开启来电通知",
    pushOn: "来电通知已开启", pushDenied: "通知已在浏览器设置中被阻止。",
    pushNo: "此浏览器不支持通知。iPhone 请点“分享”→“添加到主屏幕”，再从图标打开 Babel。",
    topupBtn: "我已付款", topupPh: "付款凭证号", topupSent: "已收到。确认付款后会为你增加分钟数。",
    delAcct: "删除我的账号", delConfirm: "删除账号、联系人和摘要？此操作无法撤销。", blockAsk: "同时拉黑此人？",
    trFail: "暂时无法翻译，请再说一遍。",
    pt1: "实时语音传译", pt2: "字幕与打字", pt3: "免手操作选项",
    g_btn: "语音引导", g_help: "帮助", g_repeat: "重复", g_next: "下一步", g_stop: "停止",
    g_welcome: "欢迎使用 Babel。我来帮你完成设置。你可以说出答案，也可以打字。你的语音会由浏览器的语音服务处理。随时说“停止”即可结束。",
    g_askLang: "你说哪种语言？例如英语、中文、斯瓦希里语或法语。", g_langSet: "语言已设为 {l}。",
    g_langRetry: "没听清语言，请再说一遍。", g_askName: "你的名字是什么？", g_nameAgain: "请再说一遍你的名字。",
    g_confirmName: "我听到的是 {n}。说“是”保留，或重新说出你的名字。",
    g_askConsent: "继续之前，你需要同意服务条款和隐私政策。简单来说：通话不会被录音，关键条款摘要会保留到你删除账号为止，翻译可能出错。你同意吗？请说“同意”或“不同意”。",
    g_consentNo: "没问题。你可以在屏幕上阅读条款，准备好后再勾选。", g_creating: "谢谢。正在为你创建号码。",
    g_fallback: "我没听到。请在高亮的输入框里打字。", g_stopped: "引导已停止。随时点“帮助”重新开始。",
    g_noListen: "你的浏览器无法收听。你可以稍后在“我”页面更改这些设置。",
    g_t1: "这是联系人页面。你连接的人会显示在这里，旁边有绿色按钮可以拨打。",
    g_t2: "要添加联系人，请把邀请链接发给对方。说“是”立即分享，说“否”跳过。",
    g_t3: "语音指令让你说“打给”加名字来发起通话。要打开吗？请说“是”或“否”。",
    g_t4: "实时字幕会在通话时把文字显示在屏幕上。要打开吗？请说“是”或“否”。",
    g_t5: "自动接听会在三秒后接听联系人的来电。要打开吗？请说“是”或“否”。",
    g_t6: "全部完成。在这个页面说“帮助”或点“帮助”按钮可以再听一遍。",
    e429: "此网络注册次数过多，请一小时后再试。", e500: "服务器出了问题，请重试。", e503: "Babel 目前已满，请稍后再试。", eNet: "无法连接 Babel，请检查网络后重试。",
    figSent: "{n} 听到的是：", figHeard: "{n} 说的是：", figWarn: "数字可能不一致，请口头确认。",
    figWrong: "数字不对", figSentWrong: "已发送", figRepeat: "{n} 说数字不对，请放慢速度再说一遍。",
    glossTitle: "我的术语表", glossHelp: "添加产品名、品牌和行业术语，Babel 会在你说话时保持准确。含义留空表示保持原样。",
    glossTerm: "术语（你的说法）", glossHint: "含义或翻译方式（可选）", glossAdd: "添加术语", glossKeep: "保持原样",
    a11yTitle: "显示与无障碍", a11yText: "文字大小", a11yNormal: "标准", a11yLarge: "大", a11yXL: "特大", a11yContrast: "高对比度", a11yMotion: "减少动画",
    aCap: "实时字幕", aAuto: "自动接听联系人的来电", aVoice: "语音指令（测试版）",
    vcHint: "语音指令会在你不通话时使用浏览器的语音服务（Chrome 为 Google）来听指令，通话内容绝不会发送给它。通话中可说“Babel 挂断”“Babel 暂停”“Babel 继续”“Babel 重复”“Babel 开启字幕”。",
    capOn: "字幕：开", capOff: "字幕：关", capYou: "你", typeChip: "改用打字", typePh: "输入你想说的话", typeSend: "发送",
    vcNo: "语音指令需要 Chrome 或 Edge，且不支持此语言。", vcPaused: "已暂停。说“Babel 继续”以恢复。",
    vcResumed: "已恢复。", vcCapOn: "字幕已开启。", vcCapOff: "字幕已关闭。", autoIn: "3 秒后自动接听…",
    vcNoContact: "没有名为 {n} 的联系人。", vcOffline: "{n} 不在线。", vcCalling: "正在呼叫 {n}。"
  }
};
const LANG_NAME = { en: "English", zh: "中文" };
let LANG_LIST = [{ code: "en", native: "English" }, { code: "zh", native: "中文" }];
function fillLangs() {
  document.querySelectorAll(".langsel").forEach(sel => {
    sel.textContent = "";
    for (const x of LANG_LIST) { const o = document.createElement("option"); o.value = x.code; o.lang = x.code; o.textContent = x.native; sel.append(o); }
    sel.value = lang;
  });
}
const $ = s => document.querySelector(s);
const proto = location.protocol === "https:" ? "wss" : "ws";
const SILENCE = new ArrayBuffer(960);
const pad = n => String(n).padStart(2, "0");
const fmt = n => String(n).replace(/(\d{4})(\d{0,4})/, "$1 $2").trim();

let me = null;
try { me = JSON.parse(localStorage.getItem("babel.me") || "null"); } catch {}
let lang = (me && me.lang) || ((navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en");
const TC = {}, uiLoading = {};
const t = () => TC[lang] || (TC[lang] = Object.assign({}, T.en, T[lang] || {}));
async function loadUi(l) {
  try { const c = localStorage.getItem("babel.ui." + l); if (c && !T[l]) { T[l] = JSON.parse(c); delete TC[l]; if (l === lang) render(); } } catch {}
  try {
    const p = await (await fetch("/api/ui/" + l)).json();
    if (p && Object.keys(p).length) {
      T[l] = p; delete TC[l];
      try { localStorage.setItem("babel.ui." + l, JSON.stringify(p)); } catch {}
      if (l === lang) render();
    }
  } catch {}
}
const saveMe = () => localStorage.setItem("babel.me", JSON.stringify(me));

let ctx, analyser, micNode, micStream, workletLoaded = false, wake, raf;
let sig, sigTimer, audioWs, audioClosing = false, recShown = false;
let st = "idle", call = null, muted = false, pendingCancel = false;
let timer = null, ringTimer = null;
let headphones = localStorage.getItem("babel.hp") === "1";
let playAt = 0, tail = Promise.resolve(), curUtt = [], prevUtt = [];

// ---------- i18n ----------
function render() {
  const s = t();
  document.documentElement.lang = lang === "zh" ? "zh-CN" : lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  if (!T[lang] && !uiLoading[lang]) { uiLoading[lang] = true; loadUi(lang); }
  document.querySelectorAll("[data-i]").forEach(e => { e.textContent = s[e.dataset.i]; });
  document.querySelectorAll("[data-ph]").forEach(e => { e.placeholder = s[e.dataset.ph]; });
  const ao = $("#aTxt").options; ao[0].text = s.a11yNormal; ao[1].text = s.a11yLarge; ao[2].text = s.a11yXL;
  document.querySelectorAll(".langsel").forEach(sel => { sel.value = lang; });
  $("#name").placeholder = lang === "zh" ? "例如：小明" : "e.g. Samuel";
  renderPeople(); renderRecents(); setNet(sig && sig.readyState === 1);
  $("#hp").checked = headphones; paintHp(); paintPush(); paintCap();
  if (me) { $("#myNumber").textContent = fmt(me.number); $("#myName").value = me.name || ""; $("#recCode").textContent = recShown ? fmtRec(me.recovery) : "••••-••••-••••"; }
}
function toast(msg) {
  const el = $("#toast"); el.textContent = msg; el.hidden = false;
  clearTimeout(toast.h); toast.h = setTimeout(() => { el.hidden = true; }, 3200);
}
function setNet(on) { $("#net").classList.toggle("on", !!on); $("#netText").textContent = on ? t().online : t().offline; }

// ---------- api ----------
async function api(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) { const e = new Error(String(r.status)); e.status = r.status; throw e; }
  return r.json();
}
function setLang(l) {
  lang = l;
  if (me) { me.lang = l; saveMe(); api("/api/profile", { token: me.token, lang: l }).catch(() => {}); }
  render();
}
document.querySelectorAll(".langsel").forEach(sel => { sel.onchange = () => setLang(sel.value); });
$("#hp").onchange = e => { headphones = e.target.checked; localStorage.setItem("babel.hp", headphones ? "1" : "0"); };
$("#myName").onchange = e => {
  me.name = e.target.value.trim() || "Guest"; saveMe();
  api("/api/profile", { token: me.token, name: me.name }).catch(() => {});
};

// ---------- boot / onboarding ----------
$("#register").onclick = async () => {
  if (!$("#agree").checked) { toast(t().needAgree); return; }
  let d;
  try { d = await api("/api/register", { name: $("#name").value.trim(), lang, agree: true }); }
  catch (e) { const s = e && e.status; toast(s === 429 ? t().e429 : s === 400 ? t().needAgree : s === 503 ? t().e503 : s ? t().e500 : t().eNet); return; }
  me = { token: d.token, number: d.number, name: d.name, lang: d.lang, invite: d.invite, recovery: d.recovery }; saveMe();
  showHome();
};
$("#haveAcct").onclick = () => { $("#restoreBox").hidden = !$("#restoreBox").hidden; };
$("#restoreBtn").onclick = async () => {
  try {
    const d = await api("/api/restore", { number: $("#rNum").value.replace(/\D/g, ""), code: $("#rCode").value });
    me = { token: d.token, number: d.number, name: d.name, lang: d.lang, invite: d.invite, recovery: d.recovery }; lang = d.lang; saveMe(); showHome();
  } catch { toast(t().restoreFail); }
};
function fmtRec(c) { return (c || "").replace(/(.{4})(?=.)/g, "$1-"); }
let A11Y = { text: "1", hc: false, cap: false, auto: false, voice: false, motion: !!(window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches) };
try { Object.assign(A11Y, JSON.parse(localStorage.getItem("babel.a11y") || "{}")); } catch {}
function applyA11y() {
  const r = document.documentElement;
  r.style.fontSize = { 1: "", 2: "19px", 3: "23px" }[A11Y.text] || "";
  r.dataset.contrast = A11Y.hc ? "high" : ""; r.dataset.motion = A11Y.motion ? "reduce" : "";
  $("#aTxt").value = A11Y.text; $("#aHc").checked = A11Y.hc; $("#aMo").checked = A11Y.motion;
  $("#aCap").checked = A11Y.cap; $("#aAuto").checked = A11Y.auto; $("#aVoice").checked = A11Y.voice; paintCap();
}
function saveA11y() { try { localStorage.setItem("babel.a11y", JSON.stringify(A11Y)); } catch {} applyA11y(); }
$("#aTxt").onchange = e => { A11Y.text = e.target.value; saveA11y(); };
$("#aHc").onchange = e => { A11Y.hc = e.target.checked; saveA11y(); };
$("#aMo").onchange = e => { A11Y.motion = e.target.checked; saveA11y(); };
$("#aCap").onchange = e => { A11Y.cap = e.target.checked; saveA11y(); sendSig({ type: "pref", captions: A11Y.cap }); };
$("#aAuto").onchange = e => { A11Y.auto = e.target.checked; saveA11y(); };
$("#aVoice").onchange = e => { A11Y.voice = e.target.checked; saveA11y(); if (A11Y.voice) startVoice(); else stopVoice(); };
applyA11y();
// ---------- captions, typing, voice commands ----------
let capLines = [], vcWant = false, vcPause = false, rec = null;
function paintCap() {
  $("#capChip").textContent = A11Y.cap ? t().capOn : t().capOff; $("#typeChip").textContent = t().typeChip;
  $("#tSend").textContent = t().typeSend; $("#tIn").placeholder = t().typePh; $("#tIn").setAttribute("aria-label", t().typePh);
  $("#capChip").hidden = st !== "active"; $("#typeChip").hidden = st !== "active"; if (!A11Y.cap) $("#cCap").hidden = true;
}
function addCap(m) {
  if (!A11Y.cap) return;
  capLines.push({ who: m.mine ? t().capYou : (m.who || ""), text: m.text }); capLines = capLines.slice(-4);
  const box = $("#cCap"); box.textContent = ""; box.hidden = false;
  for (const l of capLines) box.append(el("div", "", l.who + ": " + l.text));
}
$("#capChip").onclick = () => { A11Y.cap = !A11Y.cap; saveA11y(); sendSig({ type: "pref", captions: A11Y.cap }); };
$("#typeChip").onclick = () => { const r = $("#typeRow"); r.hidden = !r.hidden; if (!r.hidden) $("#tIn").focus(); };
function sendTyped() {
  const v = $("#tIn").value.trim(); if (!v || !audioWs || audioWs.readyState !== 1) return;
  audioWs.send(JSON.stringify({ type: "say_text", text: v })); $("#tIn").value = "";
}
$("#tSend").onclick = sendTyped;
$("#tIn").onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); sendTyped(); } };
function runCmd(m) {
  if (m.c === "repeat") { $("#replay").click(); return; }
  if (m.c === "caps_on") { A11Y.cap = true; saveA11y(); } else if (m.c === "caps_off") { A11Y.cap = false; saveA11y(); }
  const k = { pause: t().vcPaused, resume: t().vcResumed, caps_on: t().vcCapOn, caps_off: t().vcCapOff }[m.c];
  if (k) { setHint(k); announce(k); }
}
const SR_LANG = { en: "en-US", zh: "zh-CN", sw: "sw-KE", fr: "fr-FR", ar: "ar-SA", es: "es-ES", pt: "pt-BR", hi: "hi-IN", de: "de-DE", ja: "ja-JP", ko: "ko-KR", ru: "ru-RU", tr: "tr-TR" };
const VC = {
  en: { answer: ["answer", "accept", "pick up"], decline: ["decline", "reject", "ignore"], call: ["call"], people: ["people", "contacts"], recents: ["recents", "history"], me: ["settings", "profile"], help: ["help", "guide me"] },
  zh: { answer: ["接听", "接电话"], decline: ["拒绝", "挂断"], call: ["打给", "呼叫", "拨打"], people: ["联系人"], recents: ["最近通话"], me: ["设置"], help: ["帮助"] },
  sw: { answer: ["jibu", "pokea"], decline: ["kataa"], call: ["mpigie", "piga simu kwa"], people: ["watu"], recents: ["simu za hivi karibuni"], me: ["mipangilio"], help: ["msaada"] }
};
function nrm(s) { return (s || "").toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").replace(/\s+/g, " ").trim(); }
function say(msg) {
  announce(msg);
  try { if (A11Y.voice && window.speechSynthesis) { const u = new SpeechSynthesisUtterance(msg); u.lang = SR_LANG[lang] || "en-US"; speechSynthesis.cancel(); speechSynthesis.speak(u); } } catch {}
}
function handleCommand(raw) {
  const text = nrm(raw), lex = {};
  for (const k of Object.keys(VC.en)) lex[k] = [...VC.en[k], ...((VC[lang] || {})[k] || [])];
  const hit = arr => arr.find(w => text === w || text.startsWith(w + " ") || (/[\u4e00-\u9fff]/.test(w) && text.startsWith(w)));
  if (st === "incoming") { if (hit(lex.answer)) return acceptCall(); if (hit(lex.decline)) return declineCall(); return; }
  if (st !== "idle") return;
  if (hit(lex.help)) return guideTour();
  const w = hit(lex.call);
  if (w) {
    const rest = nrm(text.slice(w.length)); if (!rest) return;
    const cs = state.contacts.filter(c => { const n = nrm(c.name); return n && (n === rest || n.startsWith(rest) || rest.startsWith(n)); });
    const c = cs.find(x => x.online) || cs[0];
    if (!c) return say(t().vcNoContact.replace("{n}", rest));
    if (!c.online) return say(t().vcOffline.replace("{n}", c.name));
    say(t().vcCalling.replace("{n}", c.name)); return placeCall(c.number);
  }
  for (const tab of ["people", "recents", "me"]) if (hit(lex[tab])) { selectTab(tab); return; }
}
function startVoice() {
  const S = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!S || !SR_LANG[lang]) { toast(t().vcNo); A11Y.voice = false; saveA11y(); return; }
  vcWant = true; if (rec) return;
  rec = new S(); rec.lang = SR_LANG[lang]; rec.continuous = true; rec.interimResults = false;
  rec.onresult = e => { const r = e.results[e.results.length - 1]; if (r.isFinal) handleCommand(r[0].transcript); };
  rec.onerror = ev => { if (ev.error === "not-allowed" || ev.error === "service-not-allowed") { vcWant = false; A11Y.voice = false; saveA11y(); toast(t().micErr); } };
  rec.onend = () => { rec = null; if (vcWant && !vcPause) setTimeout(startVoice, 400); };
  try { rec.start(); } catch { rec = null; }
}
function stopVoice() { vcWant = false; if (rec) { try { rec.stop(); } catch {} } rec = null; }
function pauseVoice() { vcPause = true; if (rec) { try { rec.stop(); } catch {} } }
$("#recBtn").onclick = () => { recShown = !recShown; render(); };
$("#topupBtn").onclick = () => { const r = $("#topupRef").value.trim(); if (r) sendSig({ type: "topup_request", ref: r }); };
$("#delBtn").onclick = () => { if (confirm(t().delConfirm)) sendSig({ type: "delete_account" }); };
function paintPush() {
  const on = typeof Notification !== "undefined" && Notification.permission === "granted" && localStorage.getItem("babel.push") === "1";
  $("#pushBtn").textContent = on ? t().pushOn : t().pushBtn;
}
async function syncPush() {
  try {
    if (!("serviceWorker" in navigator) || !("PushManager" in window) || typeof Notification === "undefined" || Notification.permission !== "granted") return;
    const reg = await navigator.serviceWorker.ready, sub = await reg.pushManager.getSubscription();
    if (sub) sendSig({ type: "push_sub", sub: sub.toJSON() });
  } catch {}
}
$("#pushBtn").onclick = async () => {
  try {
    if (!("serviceWorker" in navigator) || !("PushManager" in window) || typeof Notification === "undefined") { toast(t().pushNo); return; }
    if ((await Notification.requestPermission()) !== "granted") { toast(t().pushDenied); return; }
    const reg = await navigator.serviceWorker.ready;
    const { key } = await (await fetch("/api/push-key")).json();
    if (!key) { toast(t().pushNo); return; }
    const raw = atob((key + "=".repeat((4 - key.length % 4) % 4)).replace(/-/g, "+").replace(/_/g, "/"));
    const sub = await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: Uint8Array.from(raw, ch => ch.charCodeAt(0)) });
    sendSig({ type: "push_sub", sub: sub.toJSON() });
    localStorage.setItem("babel.push", "1"); paintPush(); toast(t().pushOn);
  } catch { toast(t().pushNo); }
};
// ---------- spoken guide: set up and learn the app by voice ----------
const G = { on: false, id: 0, cmd: null, stopListen: null };
const YN = { en: { yes: ["yes", "yeah", "yep", "ok", "okay", "sure", "agree", "i agree", "please"], no: ["no", "nope", "not", "do not agree", "dont agree", "skip"] },
  zh: { yes: ["是", "好", "同意", "好的", "可以", "要"], no: ["不", "否", "不同意", "不要", "跳过"] },
  sw: { yes: ["ndiyo", "sawa", "nakubali"], no: ["hapana"] } };
const CT = { en: { next: ["next", "continue"], repeat: ["repeat", "again", "say again"], stop: ["stop", "quit", "cancel"] },
  zh: { next: ["下一步", "继续"], repeat: ["重复", "再说一遍"], stop: ["停止", "退出", "取消"] },
  sw: { next: ["endelea"], repeat: ["rudia"], stop: ["acha", "simamisha"] } };
const LW = { en: ["english", "英语", "英文"], zh: ["chinese", "mandarin", "中文", "汉语", "普通话"], sw: ["swahili", "kiswahili", "斯瓦希里语"], lg: ["luganda"], fr: ["french", "francais", "français", "法语"],
  ar: ["arabic", "阿拉伯语"], es: ["spanish", "espanol", "español", "西班牙语"], pt: ["portuguese", "葡萄牙语"], hi: ["hindi", "印地语"], de: ["german", "deutsch", "德语"],
  ja: ["japanese", "日语"], ko: ["korean", "韩语"], ru: ["russian", "俄语"], tr: ["turkish", "土耳其语"] };
const GW = (m, k) => [...m.en[k], ...((m[lang] || {})[k] || [])];
const hasListen = () => !!(window.SpeechRecognition || window.webkitSpeechRecognition);
function has(words, s) { const t = nrm(s); return words.some(w => /[\u4e00-\u9fff]/.test(w) ? t.includes(w) : new RegExp("(^| )" + w + "( |$)").test(t)); }
function yesNo(s) { if (has(GW(YN, "no"), s)) return false; if (has(GW(YN, "yes"), s)) return true; return undefined; }
function matchLang(s) { for (const x of LANG_LIST) if (has([...(LW[x.code] || []), x.native.toLowerCase()], s)) return x.code; return undefined; }
function gShow(text) { $("#gText").textContent = text; $("#guide").hidden = false; }
function gAbortWait() { try { if (window.speechSynthesis) speechSynthesis.cancel(); } catch {} if (G.stopListen) G.stopListen(); }
function gStop() { G.on = false; G.id++; G.cmd = null; gAbortWait(); $("#guide").hidden = true; }
function gSay(text) {
  gShow(text);
  return new Promise(res => {
    if (!window.speechSynthesis || typeof SpeechSynthesisUtterance === "undefined") return res();
    const u = new SpeechSynthesisUtterance(text); u.lang = SR_LANG[lang] || "en-US";
    const tm = setTimeout(res, Math.max(3000, text.length * 95)); const done = () => { clearTimeout(tm); res(); };
    u.onend = done; u.onerror = done; speechSynthesis.cancel(); speechSynthesis.speak(u);
  });
}
function listen(ms = 9000) {
  return new Promise(res => {
    const S = window.SpeechRecognition || window.webkitSpeechRecognition; if (!S) return res(null);
    pauseVoice();
    const r = new S(); r.lang = SR_LANG[lang] || "en-US"; r.interimResults = false; r.continuous = false; let done = false, tm = null;
    const fin = v => { if (done) return; done = true; clearTimeout(tm); G.stopListen = null; try { r.stop(); } catch {} vcPause = false; if (A11Y.voice) startVoice(); res(v); };
    tm = setTimeout(() => fin(""), ms); G.stopListen = () => fin("");
    r.onresult = e => fin((e.results[0][0].transcript || "").trim()); r.onerror = () => fin(""); r.onend = () => fin("");
    try { r.start(); } catch { fin(null); }
  });
}
async function gAsk(text) {
  await gSay(text); if (!G.on || G.cmd) return "";
  const a = await listen();
  if (a) {
    if (has(GW(CT, "stop"), a)) { gStop(); return ""; }
    if (has(GW(CT, "repeat"), a)) { G.cmd = "repeat"; return ""; }
    if (has(GW(CT, "next"), a)) { G.cmd = "next"; return ""; }
  }
  return a;
}
async function gAskUntil(first, again, test, id) {
  let prompt = first;
  for (let i = 0; i < 3; i++) {
    const a = await gAsk(prompt);
    if (!G.on || G.id !== id) return undefined;
    const c = G.cmd; G.cmd = null;
    if (c === "next") return null;
    if (c === "repeat") { prompt = first; i--; continue; }
    const v = test(a || "");
    if (v !== undefined && v !== null && v !== "") return v;
    prompt = again;
  }
  return null;
}
async function guideSignup() {
  gStop(); const id = ++G.id; G.on = true; const live = () => G.on && G.id === id;
  await gSay(t().g_welcome); if (!live()) return;
  if (!hasListen()) { await gSay(t().g_fallback); if (live()) { $("#name").focus(); G.on = false; } return; }
  const code = await gAskUntil(t().g_askLang, t().g_langRetry, matchLang, id); if (code === undefined) return;
  if (code) { setLang(code); await gSay(t().g_langSet.replace("{l}", LANG_NAME[code])); if (!live()) return; }
  let name = "";
  for (let i = 0; i < 3 && live() && !name; i++) {
    const n = await gAskUntil(t().g_askName, t().g_nameAgain, s => s.trim() || undefined, id); if (n === undefined) return; if (!n) break;
    $("#name").value = n;
    const q = t().g_confirmName.replace("{n}", n);
    const yn = await gAskUntil(q, q, yesNo, id); if (yn === undefined) return;
    if (yn === true) name = n;
  }
  if (!name) { await gSay(t().g_fallback); if (live()) { $("#name").focus(); G.on = false; } return; }
  const agree = await gAskUntil(t().g_askConsent, t().g_askConsent, yesNo, id); if (agree === undefined) return;
  if (agree !== true) { await gSay(t().g_consentNo); if (live()) { $("#agree").focus(); G.on = false; $("#guide").hidden = true; } return; }
  $("#agree").checked = true; await gSay(t().g_creating); if (!live()) return;
  localStorage.setItem("babel.tour", "1"); G.on = false; $("#guide").hidden = true; $("#register").click();
}
async function guideTour() {
  gStop(); const id = ++G.id; G.on = true; const live = () => G.on && G.id === id;
  selectTab("people"); await gSay(t().g_t1); if (!live()) return;
  if (!hasListen()) { await gSay(t().g_t2); await gSay(t().g_noListen); }
  else {
    const share = await gAskUntil(t().g_t2, t().g_t2, yesNo, id); if (share === undefined) return;
    if (share === true) $("#shareNum").click();
    for (const [key, apply] of [["g_t3", () => { A11Y.voice = true; saveA11y(); startVoice(); }],
        ["g_t4", () => { A11Y.cap = true; saveA11y(); sendSig({ type: "pref", captions: true }); }], ["g_t5", () => { A11Y.auto = true; saveA11y(); }]]) {
      const y = await gAskUntil(t()[key], t()[key], yesNo, id); if (y === undefined) return; if (y === true) apply();
    }
  }
  await gSay(t().g_t6); if (live()) { G.on = false; $("#guide").hidden = true; }
}
$("#helpBtn").onclick = () => guideTour();
$("#guideBtn").onclick = () => guideSignup();
$("#gRepeat").onclick = () => { G.cmd = "repeat"; gAbortWait(); };
$("#gNext").onclick = () => { G.cmd = "next"; gAbortWait(); };
$("#gStop").onclick = () => { gStop(); toast(t().g_stopped); };

async function boot() {
  try { const L = await (await fetch("/api/languages")).json(); for (const x of L) LANG_NAME[x.code] = x.native; LANG_LIST = L; } catch {}
  fillLangs(); render();
  if (me) {
    try {
      const r = await fetch("/api/me?token=" + encodeURIComponent(me.token));
      if (r.ok) { me = { ...me, ...(await r.json()) }; lang = me.lang; saveMe(); showHome(); return; }
      if (r.status === 404) { me = null; localStorage.removeItem("babel.me"); }
      else { showHome(); return; }
    } catch { showHome(); return; }
  }
  if (localStorage.getItem("babel.pendingInvite")) $("#invBanner").hidden = false;
  $("#onboard").hidden = false;
}
function showHome() {
  $("#onboard").hidden = true; $("#home").hidden = false;
  render(); selectTab("people"); connectSignal();
  if (localStorage.getItem("babel.tour")) { localStorage.removeItem("babel.tour"); setTimeout(guideTour, 900); }
}
function selectTab(id) {
  $("#pageTitle").textContent = t()["tab" + id.charAt(0).toUpperCase() + id.slice(1)] || "";
  for (const k of ["people", "recents", "me"]) $("#p-" + k).hidden = k !== id;
  document.querySelectorAll(".tabs button").forEach(b => b.toggleAttribute("aria-current", false));
  const b = document.querySelector(`.tabs button[data-tab="${id}"]`); b.setAttribute("aria-current", "page");
  document.querySelectorAll(".tabs button:not([aria-current])").forEach(x => x.removeAttribute("aria-current"));
}
document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => selectTab(b.dataset.tab));

// ---------- number readback and glossary ----------
let figTimer;
function showFig(m) {
  const box = $("#cFig"); box.textContent = ""; clearTimeout(figTimer);
  const items = (m.items || []).join(" · ");
  if (!items && !m.warn) { box.hidden = true; return; }
  const lead = (m.dir === "sent" ? t().figSent : t().figHeard).replace("{n}", m.who || "");
  box.append(el("div", "", lead + (items ? " " + items : "")));
  if (m.warn) box.append(el("div", "", t().figWarn));
  if (m.dir === "heard") {
    const b = el("button", "chip", t().figWrong);
    b.onclick = () => { if (audioWs && audioWs.readyState === 1) audioWs.send(JSON.stringify({ type: "numbers_wrong" })); b.textContent = t().figSentWrong; b.disabled = true; };
    box.append(b);
  }
  box.className = m.warn ? "warn" : ""; box.hidden = false;
  announce(lead + (items ? " " + items : "") + (m.warn ? ". " + t().figWarn : ""));
  figTimer = setTimeout(() => { box.hidden = true; }, 20000);
}
function renderGloss(list) {
  const box = $("#glossList"); box.textContent = "";
  list.forEach((g, i) => {
    const r = el("div", "kvr"); r.append(el("span", "", g.term), el("b", "", g.hint || t().glossKeep));
    const x = el("button", "more", "✕"); x.onclick = () => sendSig({ type: "gloss_del", i }); r.append(x); box.append(r);
  });
}
$("#gAdd").onclick = () => {
  const term = $("#gTerm").value.trim(); if (!term) return;
  sendSig({ type: "gloss_add", term, hint: $("#gHint").value.trim() }); $("#gTerm").value = ""; $("#gHint").value = "";
};

// ---------- call summary ----------
let sums = [], curSum = null;
function openSummary(rec) {
  curSum = rec.call; const s = t();
  $("#sumT").textContent = s.sumTitle;
  $("#sumWith").textContent = s.sumWith.replace("{n}", rec.with).replace("{m}", rec.min);
  const rows = $("#sumRows"); rows.textContent = "";
  for (const [k, v] of rec.rows) { const d = el("div", "kvr"); d.append(el("span", "", k), el("b", "", v)); rows.append(d); }
  if (!rec.rows.length) rows.append(el("p", "hint", s.sumNone));
  const op = $("#sumOpen"); op.textContent = "";
  if (rec.open.length) { op.append(el("p", "sec", s.sumOpen)); for (const x of rec.open) op.append(el("p", "", "• " + x)); }
  const they = s.sumThey.replace("{n}", rec.with);
  $("#sumStat").textContent = rec.conf_me ? (rec.conf_them ? they + " · " + s.sumYou : s.sumWait.replace("{n}", rec.with)) : (rec.conf_them ? they : "");
  $("#sumConfirm").hidden = rec.conf_me || !rec.rows.length; $("#sumConfirm").textContent = s.sumConfirm; $("#sumClose").textContent = s.sumClose;
  lastFocus = document.activeElement; $("#summary").hidden = false;
  ($("#sumConfirm").hidden ? $("#sumClose") : $("#sumConfirm")).focus(); announce(s.sumTitle);
}
$("#sumConfirm").onclick = () => sendSig({ type: "confirm", call: curSum });
$("#sumClose").onclick = () => closeOverlay($("#summary"));

// ---------- people ----------
const PHONE = '<svg viewBox="0 0 24 24"><path d="M6.6 10.8c1.4 2.8 3.8 5.1 6.6 6.6l2.2-2.2c.3-.3.7-.4 1-.2 1.1.4 2.3.6 3.6.6.6 0 1 .4 1 1V20c0 .6-.4 1-1 1C10.6 21 3 13.4 3 4c0-.6.4-1 1-1h3.5c.6 0 1 .4 1 1 0 1.3.2 2.5.6 3.6.1.3 0 .7-.2 1L6.6 10.8z"/></svg>';
let state = { contacts: [], req_in: [], req_out: [] };
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
const AVC = ["#24408F", "#2F6DAE", "#D61F7A", "#0F7A7A"];
const avc = n => AVC[[...(n || "?")].reduce((a, c) => a + c.codePointAt(0), 0) % AVC.length];
function person(p, sub, online) {
  const r = el("div", "person");
  const av = el("span", "av", (p.name || "#").trim().charAt(0).toUpperCase() || "#"); av.style.background = avc(p.name); av.append(el("i", online ? "on" : ""));
  const g = el("span", "grow"); g.append(el("b", "", p.name), el("small", "", sub));
  r.append(av, g); return r;
}
function renderPeople() {
  const s = t(), rq = $("#reqBox"), list = $("#peopleList"); rq.textContent = ""; list.textContent = "";
  if (state.req_in.length) rq.append(el("p", "sec", s.requests));
  for (const p of state.req_in) {
    const r = person(p, s.wants, false);
    const ok = el("button", "pill ok", s.accept); ok.setAttribute("aria-label", s.accept + " " + p.name); ok.onclick = () => sendSig({ type: "req_accept", from: p.number });
    const no = el("button", "more", "✕"); no.setAttribute("aria-label", s.decline + " " + p.name); no.onclick = () => sendSig({ type: "req_decline", from: p.number });
    r.append(ok, no); rq.append(r);
  }
  const cs = [...state.contacts].sort((a, b) => b.online - a.online || a.name.localeCompare(b.name));
  for (const p of cs) {
    const r = person(p, (p.online ? s.onlineSub : s.offlineSub) + " · " + LANG_NAME[p.lang], p.online);
    const c = el("button", "mini"); c.innerHTML = PHONE; c.disabled = !p.online; c.setAttribute("aria-label", s.call + " " + p.name); c.onclick = () => placeCall(p.number);
    const m = el("button", "more", "⋯"); m.setAttribute("aria-label", s.remove + " " + p.name);
    m.onclick = () => { if (confirm(s.remove + " " + p.name + "?")) sendSig({ type: "remove", number: p.number, block: confirm(s.blockAsk) }); };
    r.append(c, m); list.append(r);
  }
  for (const p of state.req_out) list.append(person(p, s.pending, false));
  $("#noPeople").hidden = !!(state.contacts.length || state.req_in.length || state.req_out.length);
}
let lastFocus = null;
function announce(msg) { const s = $("#sr"); s.textContent = ""; setTimeout(() => { s.textContent = msg; }, 60); }
function closeOverlay(el) { el.hidden = true; if (lastFocus && lastFocus.focus) lastFocus.focus(); }
$("#addOpen").onclick = () => { lastFocus = document.activeElement; $("#sheet").hidden = false; $("#shareLink").focus(); };
$("#closeSheet").onclick = () => closeOverlay($("#sheet"));
$("#shareLink").onclick = () => $("#shareNum").onclick();
$("#emptyShare").onclick = () => $("#shareNum").onclick();
$("#sendReq").onclick = () => {
  const n = $("#addNum").value.replace(/\D/g, "");
  if (n.length !== 8) { toast(t().a_unknown); return; }
  sendSig({ type: "add", to: n });
};

// ---------- recents ----------
const getRecents = () => { try { return JSON.parse(localStorage.getItem("babel.recents") || "[]"); } catch { return []; } };
function addRecent(r) { localStorage.setItem("babel.recents", JSON.stringify([r, ...getRecents()].slice(0, 50))); renderRecents(); }
function renderRecents() {
  const box = $("#recentList"); box.textContent = "";
  const a = getRecents(); $("#noRecents").hidden = a.length > 0;
  for (const r of a) {
    const row = document.createElement("button"); row.type = "button";
    row.className = "rec" + (r.dir === "missed" ? " missed" : "");
    const av = document.createElement("span"); av.className = "av"; av.textContent = (r.name || "#").trim().charAt(0).toUpperCase() || "#"; av.style.background = avc(r.name);
    const txt = document.createElement("span");
    const b = document.createElement("b"); b.textContent = r.name || fmt(r.number);
    const sm = document.createElement("small");
    const when = new Date(r.ts).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    const dur = r.dur ? ` · ${pad(r.dur / 60 | 0)}:${pad(r.dur % 60)}` : "";
    const hasSum = r.cid && sums.some(x => x.call === r.cid);
    sm.textContent = `${t()["dir" + r.dir.charAt(0).toUpperCase() + r.dir.slice(1)]} · ${fmt(r.number)} · ${when}${dur}${hasSum ? " · " + t().sumView : ""}`;
    txt.append(b, sm); row.append(av, txt);
    row.onclick = () => { const rec = r.cid && sums.find(x => x.call === r.cid); if (rec) openSummary(rec); else if (state.contacts.some(c => c.number === r.number)) placeCall(r.number); else toast(t().addFirst); };
    box.appendChild(row);
  }
}

// ---------- profile actions ----------
$("#copyNum").onclick = async () => { try { await navigator.clipboard.writeText(me.number); toast(t().copied); } catch { prompt("", me.number); } };
let shareBase = location.origin;
if (["localhost", "127.0.0.1"].includes(location.hostname))
  fetch("/api/base").then(r => r.json()).then(d => { if (d.url) shareBase = d.url; }).catch(() => {});
$("#shareNum").onclick = async () => {
  const text = `${t().shareText2} ${shareBase}/?invite=${me.invite}`;
  if (navigator.share) { try { await navigator.share({ text }); return; } catch {} }
  try { await navigator.clipboard.writeText(text); toast(t().copied); } catch { prompt("", text); }
};

// ---------- signaling ----------
function connectSignal() {
  if (!me) return;
  sig = new WebSocket(`${proto}://${location.host}/signal?token=${encodeURIComponent(me.token)}`);
  sig.onopen = () => {
    setNet(true); syncPush(); sendSig({ type: "pref", captions: !!A11Y.cap }); if (A11Y.voice) startVoice();
    const code = localStorage.getItem("babel.pendingInvite");
    if (code) { sendSig({ type: "join_invite", code }); localStorage.removeItem("babel.pendingInvite"); }
  };
  sig.onmessage = ev => onSignal(JSON.parse(ev.data));
  sig.onclose = ev => {
    setNet(false);
    if (ev.code === 1008) { localStorage.removeItem("babel.me"); location.reload(); return; }
    sigTimer = setTimeout(connectSignal, 2000);
  };
}
function sendSig(m) { if (sig && sig.readyState === 1) { sig.send(JSON.stringify(m)); return true; } return false; }
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") {
    if (me && (!sig || sig.readyState > 1)) { clearTimeout(sigTimer); connectSignal(); }
    if (st === "active") { navigator.wakeLock && navigator.wakeLock.request("screen").then(w => { wake = w; }).catch(() => {}); }
  }
});

// ---------- audio helpers ----------
async function unlockAudio() { ctx = ctx || new (window.AudioContext || window.webkitAudioContext)(); await ctx.resume(); }
document.addEventListener("pointerdown", () => { unlockAudio().catch(() => {}); }, { once: true });

function tone(freq, ms, vol = 0.12) {
  if (!ctx || ctx.state !== "running") return;
  const o = ctx.createOscillator(), g = ctx.createGain();
  o.frequency.value = freq; g.gain.value = vol; o.connect(g).connect(ctx.destination);
  o.start(); o.stop(ctx.currentTime + ms / 1000);
}
function startRing(kind) {
  stopRing();
  const play = kind === "in"
    ? () => { tone(440, 400); tone(480, 400); setTimeout(() => { tone(440, 400); tone(480, 400); }, 600); if (navigator.vibrate) navigator.vibrate([300, 200, 300]); }
    : () => tone(425, 1000, 0.08);
  play(); ringTimer = setInterval(play, kind === "in" ? 2500 : 3500);
}
function stopRing() { clearInterval(ringTimer); ringTimer = null; }

async function startMic() {
  pauseVoice();
  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 }
    });
    const src = ctx.createMediaStreamSource(micStream);
    analyser = ctx.createAnalyser(); analyser.fftSize = 512; src.connect(analyser);
    if (!workletLoaded) { await ctx.audioWorklet.addModule("/worklet.js"); workletLoaded = true; }
    micNode = new AudioWorkletNode(ctx, "pcm16"); src.connect(micNode);
    const z = ctx.createGain(); z.gain.value = 0; micNode.connect(z).connect(ctx.destination);
    micNode.port.onmessage = e => {
      if (!audioWs || audioWs.readyState !== 1) return;
      const gated = muted || (!headphones && ctx.currentTime < playAt);   // half-duplex without headphones
      audioWs.send(gated ? SILENCE : e.data);                              // silence keeps phrase timing correct
    };
    raf = requestAnimationFrame(animate);
    return true;
  } catch { stopMic(); return false; }
}
function stopMic() {
  if (micStream) micStream.getTracks().forEach(x => x.stop());
  if (micNode) micNode.disconnect();
  micStream = micNode = analyser = null;
  cancelAnimationFrame(raf);
}

// ---------- playback ----------
function enqueue(ab) {
  const p = ctx.decodeAudioData(ab); p.catch(() => {});
  tail = tail.then(async () => schedule(await p)).catch(() => {});
}
function schedule(buf, record = true) {
  const s = ctx.createBufferSource(); s.buffer = buf; s.connect(ctx.destination);
  const at = Math.max(ctx.currentTime + 0.03, playAt);
  s.start(at); playAt = at + buf.duration;
  if (record) curUtt.push(buf);
}
let lastHearing = false;
const lvl = new Uint8Array(512);
function animate() {
  raf = requestAnimationFrame(animate);
  if (!analyser) return;
  analyser.getByteTimeDomainData(lvl);
  let sum = 0; for (const v of lvl) { const d = (v - 128) / 128; sum += d * d; }
  const level = Math.sqrt(sum / lvl.length);
  const hearing = ctx.currentTime < playAt;
  const speaking = !muted && !hearing && level > 0.03;
  const orb = $("#orb");
  orb.className = "orb" + (hearing ? " them" : speaking ? " me" : "");
  orb.style.setProperty("--s", A11Y.motion ? 1 : (hearing ? 1.06 : Math.min(1.3, 1 + level * 3)));
  if (st === "active" && hearing !== lastHearing) { lastHearing = hearing; setHint(hearing ? tpl(t().hearing) : t().ready); }
}

// ---------- call screen ----------
function showCall() {
  $("#call").hidden = false;
  const name = call.name || fmt(call.number);
  $("#cAvatar").textContent = (call.name || "#").trim().charAt(0).toUpperCase() || "#";
  $("#cName").textContent = name;
  $("#cNum").textContent = fmt(call.number) + (call.lang ? " · " + LANG_NAME[call.lang] : "");
  $("#incomingBtns").hidden = st !== "incoming";
  $("#activeBtns").hidden = st === "incoming";
  $("#cTop").textContent = st === "incoming" ? t().incoming : st === "calling" ? t().calling : st === "connecting" ? t().connecting : "00:00";
  $("#mute").setAttribute("aria-pressed", muted);
  setHint(st === "active" ? t().ready : "");
  $("#cYou").textContent = `${t().youSpeak} ${LANG_NAME[lang]}`;
  $("#cNote").textContent = st === "active" ? t().callNote : "";
  $("#mute").parentElement.querySelector("span").textContent = muted ? t().unmute : t().mute;
  paintHp(); paintCap();
  const f = st === "incoming" ? $("#acceptBtn") : $("#endBtn");
  if (f && document.activeElement !== f) f.focus();
}
function tpl(s) { return s.replace("{n}", (call && call.name) || "").replace("{l}", LANG_NAME[call && call.lang] || ""); }
function stageHint(s) {
  if (st !== "active") return;
  if (s === "translating") setHint(t().translating);
  else if (s === "failed") { setHint(t().trFail, true); setTimeout(() => { if (st === "active" && !lastHearing) setHint(t().ready); }, 3000); }
  else if (s === "delivered") { setHint(tpl(t().delivered)); setTimeout(() => { if (st === "active" && !lastHearing) setHint(t().ready); }, 2500); }
}
function paintHp() { $("#hpChip").textContent = headphones ? t().hpOn : t().hpOff; $("#hpChip").hidden = st === "incoming"; }
$("#hpChip").onclick = () => { headphones = !headphones; localStorage.setItem("babel.hp", headphones ? "1" : "0"); $("#hp").checked = headphones; paintHp(); };
function setHint(text, err = false) { const h = $("#cHint"); h.textContent = text; h.className = err ? "err" : ""; }
function startTimer() {
  call.startedAt = Date.now();
  timer = setInterval(() => {
    const s = Math.floor((Date.now() - call.startedAt) / 1000);
    $("#cTop").textContent = `${pad(s / 60 | 0)}:${pad(s % 60)}`;
  }, 1000);
}
function cleanup() {
  stopRing(); clearInterval(timer); timer = null;
  audioClosing = true; if (audioWs) { try { audioWs.close(); } catch {} audioWs = null; }
  stopMic();
  if (wake) { wake.release().catch(() => {}); wake = null; }
  playAt = 0; tail = Promise.resolve(); curUtt = []; prevUtt = []; muted = false; lastHearing = false;
  st = "idle"; call = null; $("#call").hidden = true; $("#cFig").hidden = true;
  capLines = []; $("#cCap").textContent = ""; $("#cCap").hidden = true; $("#typeRow").hidden = true; vcPause = false; if (A11Y.voice) startVoice();
}
function finish(label, dirOverride) {
  if (call) {
    const dir = dirOverride || (call.dir === "out" ? "out" : call.startedAt ? "in" : "missed");
    const dur = call.startedAt ? Math.floor((Date.now() - call.startedAt) / 1000) : 0;
    addRecent({ number: call.number, name: call.name, dir, ts: Date.now(), dur, cid: call.id });
  }
  cleanup(); if (label) toast(label);
}

// ---------- call actions ----------
async function placeCall(num) {
  if (st !== "idle") return;
  await unlockAudio();
  if (!(await startMic())) { toast(t().micErr); return; }
  const p = state.contacts.find(c => c.number === num) || {};
  muted = false; call = { id: null, number: num, name: p.name || "", lang: p.lang || "", dir: "out" }; st = "calling";
  showCall(); startRing("out");
  if (!sendSig({ type: "call", to: num })) { cleanup(); toast(t().u_offline); }
}
async function acceptCall() {
  stopRing(); await unlockAudio();
  if (!(await startMic())) { sendSig({ type: "decline", call: call.id }); cleanup(); toast(t().micErr); return; }
  muted = false; st = "connecting"; showCall();
  sendSig({ type: "accept", call: call.id });
}
function declineCall() { sendSig({ type: "decline", call: call.id }); finish(null, "declined"); }
function hangup() {
  if (!call) return;
  if (call.id) sendSig({ type: "hangup", call: call.id }); else pendingCancel = true;
  finish(null);
}
$("#acceptBtn").onclick = acceptCall;
$("#declineBtn").onclick = declineCall;
$("#endBtn").onclick = hangup;
$("#mute").onclick = () => { muted = !muted; $("#mute").setAttribute("aria-pressed", muted); $("#mute").parentElement.querySelector("span").textContent = muted ? t().unmute : t().mute; };
$("#replay").onclick = () => { for (const b of (curUtt.length ? curUtt : prevUtt)) schedule(b, false); };

function onSignal(m) {
  switch (m.type) {
    case "ringing":
      if (pendingCancel) { pendingCancel = false; sendSig({ type: "hangup", call: m.call }); return; }
      if (!call) return;
      call.id = m.call; call.name = m.name; call.lang = m.lang; showCall(); break;
    case "unavailable":
      pendingCancel = false; cleanup(); toast(t()["u_" + m.reason] || t().failed); break;
    case "incoming":
      if (st !== "idle") { sendSig({ type: "decline", call: m.call }); break; }
      call = { id: m.call, number: m.from, name: m.name, lang: m.lang, dir: "in" }; st = "incoming";
      showCall(); startRing("in"); announce(t().incoming + ": " + (call.name || fmt(call.number)));
      if (A11Y.auto) { toast(t().autoIn); const cid = m.call; setTimeout(() => { if (st === "incoming" && call && call.id === cid) acceptCall(); }, 3000); }
      break;
    case "accepted":
      if (!call || call.id !== m.call) break;
      stopRing(); st = "active"; startTimer(); showCall(); connectAudio(); announce(t().ready);
      if (navigator.wakeLock) navigator.wakeLock.request("screen").then(w => { wake = w; }).catch(() => {});
      break;
    case "state":
      state = m; renderPeople();
      if (m.credits !== undefined) { $("#credits").textContent = m.credits; $("#payInfo").textContent = m.pay || ""; }
      renderGloss(m.glossary || []);
      break;
    case "summaries": sums = m.list; renderRecents(); break;
    case "topup_ack": toast(t().topupSent); $("#topupRef").value = ""; break;
    case "deleted": localStorage.clear(); location.reload(); break;
    case "summary": {
      const k = sums.findIndex(r => r.call === m.rec.call);
      if (k >= 0) sums[k] = m.rec; else sums.unshift(m.rec);
      renderRecents();
      if (!$("#summary").hidden && curSum === m.rec.call) openSummary(m.rec);
      else if (m.open && st === "idle") openSummary(m.rec);
      break;
    }
    case "add_result":
      if (m.ok) { toast(m.name ? `${t().connectedWith} ${m.name}` : t().requested); closeOverlay($("#sheet")); $("#addNum").value = ""; }
      else toast(t()["a_" + m.reason] || t().failed);
      break;
    case "ended":
      if (!call || call.id !== m.call) break;
      finish(t()["e_" + m.reason] || t().ended); break;
  }
}

// ---------- in-call audio socket ----------
function connectAudio() {
  if (!call || st !== "active") return;
  audioClosing = false;
  const w = new WebSocket(`${proto}://${location.host}/ws/${call.id}?token=${encodeURIComponent(me.token)}`);
  w.binaryType = "arraybuffer"; audioWs = w;
  w.onopen = () => setHint(t().ready);
  w.onmessage = ev => {
    if (typeof ev.data === "string") {
      const m = JSON.parse(ev.data);
      if (m.type === "utt") tail = tail.then(() => { if (curUtt.length) prevUtt = curUtt; curUtt = []; });
      else if (m.type === "caption") addCap(m);
      else if (m.type === "cmd") runCmd(m);
      else if (m.type === "readback") showFig(m);
      else if (m.type === "numbers_wrong") { tone(330, 150, 0.08); setHint(t().figRepeat.replace("{n}", m.who || ""), true); setTimeout(() => { if (st === "active" && !lastHearing) setHint(t().ready); }, 8000); }
      else if (m.type === "stage") stageHint(m.s);
      else if (m.type === "say") { setHint(m.text); setTimeout(() => { if (st === "active" && !lastHearing) setHint(t().ready); }, 6000); }
      else if (m.type === "unclear") { tone(330, 150, 0.08); setHint(t().unclear, true); setTimeout(() => { if (st === "active") setHint(t().ready); }, 2500); }
      return;
    }
    if (new Uint8Array(ev.data)[0] === 1) enqueue(ev.data.slice(1));
  };
  w.onclose = () => {
    if (audioWs === w && st === "active" && !audioClosing) { setHint(t().reconnecting); setTimeout(connectAudio, 1500); }
  };
}

document.addEventListener("keydown", e => {
  if (e.key !== "Escape") return;
  if (!$("#sheet").hidden) closeOverlay($("#sheet")); else if (!$("#summary").hidden) closeOverlay($("#summary"));
});
const syncInert = () => { const open = ["#call", "#summary", "#sheet"].some(s => !$(s).hidden); $("#home").inert = open; $("#onboard").inert = open; };
new MutationObserver(syncInert).observe(document.body, { subtree: true, attributes: true, attributeFilter: ["hidden"] });
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
const inv = new URLSearchParams(location.search).get("invite");
if (inv) { localStorage.setItem("babel.pendingInvite", inv); history.replaceState(null, "", location.pathname); }
boot();
</script>
</body>
</html>
''',
    "admin.html": r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Babel admin</title>
<style>
  body { font-family: system-ui, "Segoe UI", sans-serif; max-width: 720px; margin: 0 auto; padding: 20px; background: #F3F6FC; color: #0F1B3D; }
  input, button { font: inherit; padding: 10px; margin: 4px 4px 4px 0; border: 2px solid #0F1B3D; border-radius: 10px; }
  button { background: #24408F; color: #fff; border-color: #24408F; font-weight: 600; }
  table { width: 100%; border-collapse: collapse; } td, th { border-bottom: 1px solid #D5DEF0; padding: 6px; text-align: left; }
  .k { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; }
  .k div { background: #FFFFFF; padding: 12px; border-radius: 10px; } .k b { display: block; font-size: 1.4rem; }
</style></head><body>
<h1>Babel admin</h1>
<input id="key" type="password" placeholder="Admin key"><button id="go">Load</button>
<h2>Totals</h2><div class="k" id="k"></div>
<h2>Per call minute (averages, to price against provider rates)</h2><div class="k" id="pm"></div>
<h2>Pending top-ups</h2><div id="tops"></div>
<h2>Interface text (other languages)</h2>
<select id="uiLang" aria-label="Language"></select><button id="uiLoad">Load</button><button id="uiSave">Save changes</button><button id="uiGen">Generate all languages</button>
<table id="uiRows"></table>
<h2>Users</h2><table id="u"></table>
<h2>Add minutes</h2>
<input id="num" placeholder="8-digit number" inputmode="numeric"><input id="min" type="number" placeholder="Minutes"><button id="add">Add</button>
<p id="msg"></p>
<script>
const $ = s => document.querySelector(s);
const names = { calls: "Calls", minutes: "Call minutes", stt_s: "Speech-to-text seconds", llm_chars: "Translation characters", tts_chars: "Voice characters", summaries: "Summaries" };
$("#key").value = sessionStorage.getItem("k") || "";
function cards(box, obj) { box.textContent = ""; for (const [k, v] of Object.entries(obj)) { const d = document.createElement("div"), b = document.createElement("b"); b.textContent = Math.round(v * 10) / 10; d.append(b, names[k] || k); box.append(d); } }
async function load() {
  const key = $("#key").value; sessionStorage.setItem("k", key);
  const r = await fetch("/api/admin/stats?key=" + encodeURIComponent(key));
  if (!r.ok) { $("#msg").textContent = "Wrong key."; return; }
  const d = await r.json(); $("#msg").textContent = "";
  cards($("#k"), d.stats); cards($("#pm"), d.per_minute); loadTop();
  const t = $("#u"); t.textContent = "";
  for (const u of [["Number", "Name", "Lang", "Minutes", "Contacts"], ...d.users.map(u => [u.number, u.name, u.lang, u.credits, u.contacts])]) {
    const tr = document.createElement("tr"); for (const c of u) { const td = document.createElement(t.rows.length ? "td" : "th"); td.textContent = c; tr.append(td); } t.append(tr);
  }
}
async function loadTop() {
  const r = await fetch("/api/admin/topups?key=" + encodeURIComponent($("#key").value)); if (!r.ok) return;
  const box = $("#tops"); box.textContent = "";
  for (const x of await r.json()) {
    const row = document.createElement("div"); row.textContent = `${x.name} (${x.number}) ref: ${x.ref} `;
    const m = document.createElement("input"); m.type = "number"; m.placeholder = "minutes";
    const ok = document.createElement("button"); ok.textContent = "Approve"; ok.onclick = () => act(x.id, true, parseInt(m.value, 10) || 0);
    const no = document.createElement("button"); no.textContent = "Reject"; no.onclick = () => act(x.id, false, 0);
    row.append(m, ok, no); box.append(row);
  }
}
async function act(id, approve, minutes) {
  await fetch("/api/admin/topups/act", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: $("#key").value, id, approve, minutes }) });
  load();
}
fetch("/api/languages").then(r => r.json()).then(L => { for (const x of L) if (x.code !== "en" && x.code !== "zh") { const o = document.createElement("option"); o.value = x.code; o.textContent = x.native + " (" + x.code + ")"; $("#uiLang").append(o); } });
let uiOrig = {};
$("#uiLoad").onclick = async () => {
  const r = await fetch("/api/admin/ui?key=" + encodeURIComponent($("#key").value) + "&lang=" + $("#uiLang").value);
  if (!r.ok) { $("#msg").textContent = "Failed."; return; }
  const t = $("#uiRows"); t.textContent = ""; uiOrig = {};
  for (const row of (await r.json()).rows) {
    uiOrig[row.k] = row.cur; const tr = document.createElement("tr"), c1 = document.createElement("td"), c2 = document.createElement("td"), i = document.createElement("input");
    c1.textContent = row.en; i.value = row.cur; i.dataset.k = row.k; i.style.width = "100%"; c2.append(i); tr.append(c1, c2); t.append(tr);
  }
};
$("#uiSave").onclick = async () => {
  const strings = {}; document.querySelectorAll("#uiRows input").forEach(i => { if (i.value !== uiOrig[i.dataset.k]) strings[i.dataset.k] = i.value; });
  const r = await fetch("/api/admin/ui", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: $("#key").value, lang: $("#uiLang").value, strings }) });
  $("#msg").textContent = r.ok ? "Saved " + Object.keys(strings).length + " strings." : "Failed.";
};
$("#uiGen").onclick = async () => {
  await fetch("/api/admin/ui/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: $("#key").value }) });
  $("#msg").textContent = "Generating in the background. Load a language in a minute.";
};
$("#go").onclick = load;
$("#add").onclick = async () => {
  const r = await fetch("/api/admin/credit", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ key: $("#key").value, number: $("#num").value, minutes: parseInt($("#min").value, 10) || 0 }) });
  $("#msg").textContent = r.ok ? "Done. New balance: " + (await r.json()).credits : "Failed (check key and number).";
  if (r.ok) load();
};
if ($("#key").value) load();
</script></body></html>
''',
    "ui_en.json": r'''{
 "tagline": "Call anyone.\nEach hears their own language.",
 "tagSub": "Live voice calls across languages, interpreted as you speak.",
 "yourName": "Your name",
 "iSpeak": "I speak",
 "getNumber": "Get my number",
 "made": "Built in Uganda by BrytMa Tech UG",
 "tabKeypad": "Keypad",
 "tabRecents": "Recents",
 "tabMe": "Me",
 "online": "Online",
 "offline": "Connecting…",
 "dialHint": "Enter a number",
 "noRecents": "No calls yet. Open the keypad and dial a number.",
 "myNumber": "My number",
 "copy": "Copy number",
 "share": "Share number",
 "copied": "Number copied",
 "language": "Language",
 "hp": "I'm wearing headphones",
 "hpHelp": "Without headphones, your mic pauses while the other person's translation plays.",
 "calling": "Calling…",
 "incoming": "Incoming call",
 "connecting": "Connecting…",
 "accept": "Accept",
 "decline": "Decline",
 "end": "End",
 "mute": "Mute",
 "replay": "Replay",
 "ready": "Connected. Just talk.",
 "unclear": "Didn't catch that. Please repeat.",
 "reconnecting": "Reconnecting…",
 "micErr": "Microphone blocked. Allow microphone access and try again.",
 "failed": "Call failed.",
 "u_unknown": "That number isn't registered.",
 "u_offline": "They're offline right now.",
 "u_busy": "They're on another call.",
 "u_self": "That's your own number.",
 "e_declined": "Call declined.",
 "e_no_answer": "No answer.",
 "e_cancelled": "Call cancelled.",
 "e_hangup": "Call ended.",
 "e_connection_lost": "Call dropped.",
 "e_offline": "They went offline.",
 "ended": "Call ended.",
 "dirOut": "Outgoing",
 "dirIn": "Incoming",
 "dirMissed": "Missed",
 "dirDeclined": "Declined",
 "shareText": "Call me on Babel. My number:",
 "speaks": "",
 "add": "Add",
 "tabPeople": "People",
 "requests": "Requests",
 "wants": "wants to connect",
 "pending": "Request sent",
 "onlineSub": "Online",
 "offlineSub": "Offline",
 "emptyTitle": "Connect with someone first",
 "emptySteps": "1. Send them your invite link.\n2. They join and you're connected.\n3. Tap the green button to call.",
 "shareLink": "Send my invite link",
 "shareHint": "They open the link, join, and you're connected right away.",
 "addTitle": "Add a person",
 "byNumber": "Or add by their number",
 "sendReq": "Send request",
 "close": "Close",
 "call": "Call",
 "remove": "Remove",
 "invited": "You were invited. You'll be connected as soon as you join.",
 "addFirst": "Add them from the People tab first.",
 "connectedWith": "Connected with",
 "requested": "Request sent.",
 "a_unknown": "That number isn't registered.",
 "a_self": "That's your own number.",
 "a_already": "Already in your people.",
 "a_pending": "Request already sent.",
 "a_bad_code": "That invite link isn't valid.",
 "u_not_contact": "Add them first.",
 "shareText2": "Talk to me on Babel. Calls are translated live:",
 "youSpeak": "You speak",
 "hpOn": "Headphones: on",
 "hpOff": "Headphones: off · tap if you have them on",
 "unmute": "Unmute",
 "translating": "Translating…",
 "delivered": "Delivered to {n} in {l}",
 "hearing": "Hearing {n} in {l}",
 "sumTitle": "Call summary",
 "sumWith": "with {n} · {m} min",
 "sumOpen": "Still open",
 "sumNone": "No business terms were mentioned.",
 "sumConfirm": "Confirm",
 "sumYou": "You confirmed",
 "sumThey": "{n} confirmed",
 "sumWait": "Waiting for {n} to confirm",
 "sumClose": "Close",
 "sumView": "Summary",
 "minLeft": "Minutes left",
 "callNote": "A summary of key terms is written after the call.",
 "privacyNote": "After each call Babel writes a short summary of the key terms. Audio is never stored. Whoever places a call pays; receiving is free.",
 "u_no_credits": "No minutes left. See Me for how to top up.",
 "agreeA": "I agree to the",
 "terms": "Terms",
 "agreeB": "and",
 "privacy": "Privacy Policy",
 "needAgree": "Please accept the Terms and Privacy Policy.",
 "haveAcct": "I already have an account",
 "numberLbl": "Your number",
 "codeLbl": "Recovery code",
 "restoreBtn": "Restore",
 "restoreFail": "Wrong number or recovery code.",
 "recTitle": "Recovery code",
 "recShow": "Show or hide",
 "recHint": "Keep it safe. It restores your number and minutes on a new phone or after clearing the browser.",
 "pushTitle": "Call notifications",
 "pushHelp": "Get a notification when someone calls while Babel is closed.",
 "pushBtn": "Turn on call notifications",
 "pushOn": "Call notifications are on",
 "pushDenied": "Notifications are blocked in your browser settings.",
 "pushNo": "This browser can't do notifications. On iPhone, tap Share, then Add to Home Screen, and open Babel from the icon.",
 "topupBtn": "I've paid",
 "topupPh": "Payment reference",
 "topupSent": "Received. Minutes are added after we confirm your payment.",
 "delAcct": "Delete my account",
 "delConfirm": "Delete your account, contacts and summaries? This cannot be undone.",
 "blockAsk": "Also block this person?",
 "trFail": "Translation is unavailable right now. Please say it again.",
 "pt1": "Live voice interpretation",
 "pt2": "Captions and typing",
 "pt3": "Hands-free options",
 "g_btn": "Guide me by voice",
 "g_help": "Help",
 "g_repeat": "Repeat",
 "g_next": "Next",
 "g_stop": "Stop",
 "g_welcome": "Welcome to Babel. I will help you set up. You can speak your answers or type them. Your voice answers are processed by your browser's speech service. Say stop at any time.",
 "g_askLang": "Which language do you speak? For example English, Chinese, Kiswahili or French.",
 "g_langSet": "Language set to {l}.",
 "g_langRetry": "I did not catch a language. Please say it again.",
 "g_askName": "What is your name?",
 "g_nameAgain": "Please say your name again.",
 "g_confirmName": "I heard {n}. Say yes to keep it, or say your name again.",
 "g_askConsent": "To continue you must agree to the Terms and Privacy Policy. In short: your calls are not recorded, short summaries of key terms are kept until you delete your account, and translations can contain mistakes. Do you agree? Say yes or no.",
 "g_consentNo": "No problem. You can read the Terms on the screen and tick the box when you are ready.",
 "g_creating": "Thank you. Creating your number now.",
 "g_fallback": "I could not hear you. Please type your answer in the highlighted box.",
 "g_stopped": "Guide stopped. Press Help any time to start again.",
 "g_noListen": "Your browser cannot listen. You can change these settings later in Me.",
 "g_t1": "This is the People page. People you connect with appear here, with a green button to call them.",
 "g_t2": "To add someone, send them your invite link. Say yes to share it now, or no to skip.",
 "g_t3": "Voice commands let you say call, then a name, to start a call. Do you want to turn them on? Say yes or no.",
 "g_t4": "Live captions show the words on screen during calls. Do you want captions on? Say yes or no.",
 "g_t5": "Auto answer picks up calls from your contacts after three seconds. Do you want it on? Say yes or no.",
 "g_t6": "You are all set. Say help on this page, or press Help, to hear this again.",
 "e429": "Too many sign-ups from this network. Please try again in an hour.",
 "e500": "The server had a problem. Please try again.",
 "e503": "Babel is full right now. Please try later.",
 "eNet": "Cannot reach Babel. Check your connection and try again.",
 "figSent": "{n} heard:",
 "figHeard": "{n} said:",
 "figWarn": "The numbers may not match. Please confirm out loud.",
 "figWrong": "Numbers not right",
 "figSentWrong": "Sent",
 "figRepeat": "{n} says the numbers aren't right. Please say them again slowly.",
 "glossTitle": "My glossary",
 "glossHelp": "Add product names, brands and trade terms so Babel keeps them correct when you speak. Leave the meaning empty to keep a term unchanged.",
 "glossTerm": "Term (as you say it)",
 "glossHint": "Meaning or how to translate it (optional)",
 "glossAdd": "Add term",
 "glossKeep": "keep as is",
 "a11yTitle": "Display and accessibility",
 "a11yText": "Text size",
 "a11yNormal": "Normal",
 "a11yLarge": "Large",
 "a11yXL": "Extra large",
 "a11yContrast": "High contrast",
 "a11yMotion": "Reduce motion",
 "aCap": "Live captions",
 "aAuto": "Answer calls from my contacts automatically",
 "aVoice": "Voice commands (beta)",
 "vcHint": "Voice commands use your browser's speech service (in Chrome, Google's) to hear commands while you are NOT on a call. Calls are never sent to it. During a call, say “Babel hang up”, “Babel pause”, “Babel resume”, “Babel repeat”, “Babel captions on”.",
 "capOn": "Captions: on",
 "capOff": "Captions: off",
 "capYou": "You",
 "typeChip": "Type instead of speaking",
 "typePh": "Type what you want to say",
 "typeSend": "Send",
 "vcNo": "Voice commands need Chrome or Edge and are not available for this language.",
 "vcPaused": "Paused. Say “Babel resume” to continue.",
 "vcResumed": "Resumed.",
 "vcCapOn": "Captions on.",
 "vcCapOff": "Captions off.",
 "autoIn": "Answering automatically in 3 seconds…",
 "vcNoContact": "No contact named {n}.",
 "vcOffline": "{n} is offline.",
 "vcCalling": "Calling {n}."
}''',
    "worklet.js": r'''class PCM16 extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.q = [];
    this.pos = 0;
    this.out = new Int16Array(480);
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) this.q.push(ch[i]);
    while (this.pos + 1 < this.q.length) {
      const i = Math.floor(this.pos), f = this.pos - i;
      let s = this.q[i] * (1 - f) + this.q[i + 1] * f;
      s = Math.max(-1, Math.min(1, s));
      this.out[this.n++] = s * 32767;
      if (this.n === 480) {
        this.port.postMessage(this.out.buffer, [this.out.buffer]);
        this.out = new Int16Array(480);
        this.n = 0;
      }
      this.pos += this.ratio;
    }
    const drop = Math.floor(this.pos);
    if (drop > 0) { this.q.splice(0, drop); this.pos -= drop; }
    return true;
  }
}
registerProcessor('pcm16', PCM16);
''',
    "sw.js": r'''const C = 'babel-v6';
self.addEventListener('install', e => { self.skipWaiting(); e.waitUntil(caches.open(C).then(c => c.addAll(['/', '/worklet.js', '/icon.svg']))); });
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== C).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET') return;
  e.respondWith(fetch(e.request).then(r => { const cp = r.clone(); caches.open(C).then(c => c.put(e.request, cp)); return r; }).catch(() => caches.match(e.request)));
});
self.addEventListener('push', e => {
  let d = {}; try { d = e.data.json(); } catch (x) {}
  e.waitUntil(self.registration.showNotification(d.title || 'Babel', {
    body: d.body || '', tag: d.tag || 'babel', renotify: true, requireInteraction: d.tag === 'call',
    icon: '/icon.svg', vibrate: [300, 150, 300, 150, 300], data: { url: '/' }
  }));
});
self.addEventListener('notificationclick', e => {
  e.notification.close();
  e.waitUntil(self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then(list => {
    for (const c of list) { if ('focus' in c) return c.focus(); }
    return self.clients.openWindow('/');
  }));
});
''',
    "manifest.json": r'''{
  "name": "Babel by BrytMa Tech UG",
  "short_name": "Babel",
  "start_url": "/",
  "display": "standalone",
  "background_color": "#F3F6FC",
  "theme_color": "#24408F",
  "icons": [{ "src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any" }]
}
''',
    "icon.svg": r'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#14224F"/><stop offset="1" stop-color="#2F6DAE"/></linearGradient><clipPath id="c"><circle cx="196" cy="256" r="124"/></clipPath></defs><rect width="512" height="512" rx="112" fill="url(#g)"/><circle cx="196" cy="256" r="124" fill="#96D7D9"/><circle cx="316" cy="256" r="124" fill="#D61F7A"/><circle cx="316" cy="256" r="124" fill="#FCF003" clip-path="url(#c)"/></svg>''',
}

WEB_DIR = Path(__file__).resolve().parent / "web"
WEB_DIR.mkdir(exist_ok=True)
for _name, _content in ASSETS.items():
    (WEB_DIR / _name).write_text(_content, encoding="utf-8")
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")


def _make_cert(ip):
    import datetime
    import ipaddress
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Babel local")])
    san = x509.SubjectAlternativeName([x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                                       x509.IPAddress(ipaddress.ip_address(ip))])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=365)).add_extension(san, critical=False)
            .sign(key, hashes.SHA256()))
    cp, kp = Path(__file__).with_name("lan-cert.pem"), Path(__file__).with_name("lan-key.pem")
    cp.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    kp.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                     serialization.NoEncryption()))
    return str(cp), str(kp)


if __name__ == "__main__":
    import socket
    import uvicorn
    if "--lan" in sys.argv:
        try:
            import cryptography  # noqa: F401
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "cryptography"])
            importlib.invalidate_caches()
        _lan_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            _lan_sock.connect(("8.8.8.8", 80))
            _lan_ip = _lan_sock.getsockname()[0]
        except Exception:
            _lan_ip = "127.0.0.1"
        finally:
            _lan_sock.close()
        _lan_cert, _lan_key = _make_cert(_lan_ip)
        _lan_port = int(os.getenv("PORT", "8443"))
        os.environ["BABEL_LAN_URL"] = f"https://{_lan_ip}:{_lan_port}"
        print(f"\nBabel (HTTPS, same Wi-Fi): open  https://{_lan_ip}:{_lan_port}  on every device.\n"
              "Each browser shows a certificate warning once: tap Advanced, then Proceed.\n", flush=True)
        uvicorn.run(app, host="0.0.0.0", port=_lan_port, ssl_certfile=_lan_cert, ssl_keyfile=_lan_key)
    else:
        print("Babel running on http://localhost:8000", flush=True)
        uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
