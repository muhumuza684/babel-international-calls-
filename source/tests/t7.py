import os, sys, types, asyncio, json
import numpy as np
os.environ["XAI_API_KEY"]="x"; os.environ["ADMIN_KEY"]="adm"; os.environ["DATA_DIR"]="/tmp/babel_test/data7"
ON = os.environ.get("SB","1")=="1"
if ON: os.environ["SUNBIRD_TOKEN"]="tok"
sys.modules["pywebpush"]=types.ModuleType("pywebpush")
for m,attrs in {"faster_whisper":{"WhisperModel":type("W",(),{"__init__":lambda s,*a,**k:None})},"webrtcvad":{"Vad":type("V",(),{"__init__":lambda s,*a:None})},"edge_tts":{},"openai":{"AsyncOpenAI":type("O",(),{"__init__":lambda s,*a,**k:None})}}.items():
    mod=types.ModuleType(m); [setattr(mod,k,v) for k,v in attrs.items()]; sys.modules[m]=mod
sys.path.insert(0,"/tmp/babel_test"); import babel_app as main
from fastapi.testclient import TestClient
with TestClient(main.app) as c:
    langs={x["code"]:x["native"] for x in c.get("/api/languages").json()}
    print("languages:",len(langs),"| Luganda listed:","lg" in langs,"| Kiswahili:",langs.get("sw"),"| French:",langs.get("fr"))
    if not ON:
        r=c.post("/api/register",json={"name":"x","lang":"lg","agree":True}).json()
        print("without Sunbird, Luganda falls back to:",c.get("/api/me",params={"token":r["token"]}).json()["lang"]); sys.exit()
async def fake(method, path, json=None, form_fn=None):
    if path=="/tasks/translate": return {"output":{"translated_text":f"[{json['source_language']}>{json['target_language']}] {json['text']}"}}
    if path=="/tasks/audio/transcriptions": form_fn(); return {"text":"oli otya"}
    if path=="/tasks/audio/speech": return b"RIFFxxxx"
main._sb_call=fake
async def llmt(text,s,t,own=""): return f"<{s}>{t}> {text}"
main.llm_translate=llmt
async def run():
    P=main.translate_pivot
    for a in [("hello","en","lg"),("oli","lg","en"),("oli","lg","zh"),("你好","zh","lg"),("oli","lg","sw"),("bonjour","fr","lg"),("hola","es","fr")]:
        if a[1] in ("es",): continue
        print(a[1],"->",a[2],":",await P(*a))
    print("stt lg:",await main.transcribe(np.zeros(16000,dtype=np.float32),"lg"))
    print("tts lg:",await main.synth("oli","lg"))
    async def edge(text,voice): return b"EDGE:"+voice.encode()
    main._synth_edge=edge
    print("tts sw/fr voices:",await main.synth("jambo","sw"),await main.synth("salut","fr"))
    class WS:
        def __init__(s): s.j=[]; s.b=[]
        async def send_json(s,d): s.j.append(d)
        async def send_bytes(s,d): s.b.append(d)
    me=main.Peer(WS(),"lg","111"); other=main.Peer(WS(),"en","222")
    main.users["111"]={"name":"Mukasa","lang":"lg"}; main.users["222"]={"name":"Ann","lang":"en"}
    await main.interpret("r1",me,other,"Oli otya. Nze Mukasa.")
    print("listener got audio chunks:",len(other.ws.b),"| speaker stage:",[x["s"] for x in me.ws.j if x["type"]=="stage"])
    print("transcript en field:",main.transcripts["r1"][0]["en"])
    async def boom(*a,**k): raise RuntimeError("503")
    main._sb_call=boom
    me2=main.Peer(WS(),"lg","111"); other2=main.Peer(WS(),"en","222")
    await main.interpret("r2",me2,other2,"oli"); print("Sunbird down -> speaker told:",[x["s"] for x in me2.ws.j if x["type"]=="stage"])
    main._sb_call=fake
    async def badtts(text,lang): raise RuntimeError("tts down")
    main.synth=badtts
    other3=main.Peer(WS(),"en","222"); me3=main.Peer(WS(),"lg","111")
    await main.interpret("r3",me3,other3,"oli otya"); print("TTS down -> text fallback sent:",[x for x in other3.ws.j if x["type"]=="say"][:1])
asyncio.run(run())
print("ALL DONE")
