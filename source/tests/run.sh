#!/bin/sh
# Rebuilds babel_app.py, then runs every server test.
# Needs: python3 and  pip install fastapi httpx scipy numpy python-dotenv pydantic aiohttp cryptography
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/../build.py"
rm -rf /tmp/babel_test && mkdir -p /tmp/babel_test && cp "$HERE/../../babel_app.py" /tmp/babel_test/
cd /tmp/babel_test
for t in t3 t4 t5 t6 t8 t9; do echo "== $t"; python3 "$HERE/$t.py" 2>&1 | tail -1; rm -rf data*; done
echo "== t7 (Luganda, Sunbird on)"; SB=1 python3 "$HERE/t7.py" 2>&1 | tail -1; rm -rf data*
echo "== names"; python3 "$HERE/t10_names.py" babel_app.py
echo "== t7 (Sunbird off)"; SB=0 python3 "$HERE/t7.py" 2>&1 | tail -1
echo "== real start-up smoke test"; sh "$HERE/smoke.sh" 2>&1 | tail -1
