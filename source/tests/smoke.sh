#!/bin/sh
# Starts the REAL app (as `python babel_app.py --lan`), registers an account over HTTPS and checks the answer.
# Needs: pip install fastapi "uvicorn[standard]" openai edge-tts webrtcvad-wheels scipy numpy python-dotenv pydantic pywebpush aiohttp cryptography
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
rm -rf /tmp/babel_smoke && mkdir -p /tmp/babel_smoke && cp "$HERE/../../babel_app.py" /tmp/babel_smoke/ && cd /tmp/babel_smoke
export LLM_API_KEY=x STT_BACKEND=groq ADMIN_KEY=smoke PORT=8443
python3 babel_app.py --lan > app.log 2>&1 &
PID=$!; trap 'kill $PID 2>/dev/null' EXIT
for i in $(seq 1 40); do curl -ks https://localhost:8443/healthz >/dev/null 2>&1 && break; sleep 0.5; done
R=$(curl -ks -X POST https://localhost:8443/api/register -H 'Content-Type: application/json' -d '{"name":"Smoke","lang":"en","agree":true}')
echo "$R" | grep -q '"number"' && echo "SMOKE OK: real app started in --lan mode and registered an account" || { echo "SMOKE FAILED: $R"; tail -20 app.log; exit 1; }
