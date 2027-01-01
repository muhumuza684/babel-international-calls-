import os, shutil
os.chdir(os.path.dirname(os.path.abspath(__file__)))
b=open("src/server.py",encoding="utf-8").read()
boot='''"""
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

'''
old='''if not LLM_KEY:
    raise SystemExit("Set LLM_API_KEY in backend/.env")
'''
new='''if not LLM_KEY:
    LLM_KEY = input("Paste your Groq API key (gsk_...): ").strip()
    if not LLM_KEY:
        raise SystemExit("No key given.")
    with open(Path(__file__).with_name(".env"), "a", encoding="utf-8") as _f:
        _f.write(f"\\nLLM_API_KEY={LLM_KEY}\\n")
'''
assert old in b; b=b.replace(old,new)
import subprocess
if not shutil.which("node"):
    print("node not found: reusing src/web/ui_en.json (install Node.js to refresh interface strings)")
else:
  subprocess.check_call(["node", "-e", r"""const fs=require("fs");const h=fs.readFileSync("src/web/index.html","utf8");const m=h.match(/const T = (\{[\s\S]*?\n\});\nconst LANG_NAME/);if(!m)process.exit(1);const T=eval("("+m[1]+")");fs.writeFileSync("src/web/ui_en.json",JSON.stringify(T.en,null,1));"""])
assets=""
for n in ["index.html","admin.html","ui_en.json","worklet.js","sw.js","manifest.json","icon.svg"]:
    c=open("src/web/"+n,encoding="utf-8").read()
    assert "'''" not in c and not c.endswith("\\"), n
    assets+=f'    "{n}": r\'\'\'{c}\'\'\',\n'
oldtail='''WEB_DIR = Path(__file__).resolve().parent.parent / "web"
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
'''
newtail='''# ---------- embedded web app (written next to this script on every start) ----------
ASSETS = {
'''+assets+'''}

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
        print(f"\\nBabel (HTTPS, same Wi-Fi): open  https://{_lan_ip}:{_lan_port}  on every device.\\n"
              "Each browser shows a certificate warning once: tap Advanced, then Proceed.\\n", flush=True)
        uvicorn.run(app, host="0.0.0.0", port=_lan_port, ssl_certfile=_lan_cert, ssl_keyfile=_lan_key)
    else:
        print("Babel running on http://localhost:8000", flush=True)
        uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
'''
assert oldtail in b; b=b.replace(oldtail,newtail)
open("../babel_app.py","w",encoding="utf-8").write(boot+b)
