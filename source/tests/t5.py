import os, sys, types
sys.modules.setdefault("pywebpush", __import__("types").ModuleType("pywebpush"))
import os, sys, types, json, asyncio
import numpy as np
os.environ["XAI_API_KEY"]="x"; os.environ["ADMIN_KEY"]="adm"; os.environ["STT_BACKEND"]="groq"; os.environ["DATA_DIR"]="/tmp/babel_test/data5"
sys.modules["pywebpush"]=types.ModuleType("pywebpush")
for m,attrs in {"webrtcvad":{"Vad":type("V",(),{"__init__":lambda s,*a:None})},"edge_tts":{},"openai":{"AsyncOpenAI":type("O",(),{"__init__":lambda s,*a,**k:None})}}.items():
    mod=types.ModuleType(m); [setattr(mod,k,v) for k,v in attrs.items()]; sys.modules[m]=mod
sys.modules.pop("faster_whisper",None)
sys.path.insert(0,"/tmp/babel_test"); import babel_app as main
assert main.stt is None and "faster_whisper" not in sys.modules, "local model loaded in groq mode"
print("groq mode: local Whisper not loaded: ok")
class Seg:
    def __init__(s,a,n): s.avg_logprob=a; s.no_speech_prob=n
class R:
    def __init__(s,t,segs): s.text=t; s.segments=segs
class TR:
    def __init__(s,r): s.r=r; s.kw=None
    async def create(s,**kw): s.kw=kw; return s.r
good=TR(R(" Hello there",[Seg(-0.2,0.01)])); main.stt_client=types.SimpleNamespace(audio=types.SimpleNamespace(transcriptions=good))
x=np.zeros(16000,dtype=np.float32)
print("good:",asyncio.run(main.transcribe(x,"en")), "| wav sent:", good.kw["file"][2], len(good.kw["file"][1])>1000, "| lang:", good.kw["language"])
bad=TR(R("uh",[Seg(-2.5,0.9)])); main.stt_client=types.SimpleNamespace(audio=types.SimpleNamespace(transcriptions=bad))
print("low confidence rejected:",asyncio.run(main.transcribe(x,"en")))
class Boom:
    async def create(s,**k): raise RuntimeError("429")
main.stt_client=types.SimpleNamespace(audio=types.SimpleNamespace(transcriptions=Boom()))
print("api error handled:",asyncio.run(main.transcribe(x,"en")))
from fastapi.testclient import TestClient
with TestClient(main.app) as c:
    assert c.get("/healthz").json()=={"ok":True}; print("healthz ok")
    codes=[c.post("/api/register",json={"name":"u","lang":"en","agree":True}).status_code for _ in range(12)]
    print("register codes:",codes[:10].count(200),"x200, then",codes[10:])
