# Babel
Live voice interpretation calls. Built in Uganda by BrytMa Tech UG.

## Run it
    python babel_app.py --lan      # same Wi-Fi, HTTPS (phones need HTTPS for the microphone)
    python babel_app.py            # this computer only, http://localhost:8000
First run installs what it needs, asks for your Groq key once, and downloads the speech model.
Settings live in `.env` (copy `.env.example`). Data (accounts, summaries, top-ups, backups) stays next to
`babel_app.py`: `users.json`, `stats.json`, `topups.json`, `ui/`, `backups/`. Keep those; never delete them to "clean up".

## Update
Replace `babel_app.py` with the new one and restart. Nothing else changes.

## What is in this folder
| File | What it is |
|---|---|
| `babel_app.py` | the whole app in one file: run this |
| `.env.example` | settings template |
| `DEPLOY.md` | put it on a server with a real address |
| `ACCESSIBILITY.md` | accessibility review: what is built, what is not, what you may claim |
| `Dockerfile`, `docker-compose.yml`, `Caddyfile` | server kit (see DEPLOY.md) |
| `source/` | for developers: readable source, build script and tests |

## For developers (`source/`)
`src/server.py` is the server, `src/web/` the pages. `python build.py` writes `../babel_app.py`.
`sh tests/run.sh` rebuilds and runs all server tests; `tests/a11y/` holds the accessibility and page checks.

## Try it on GitHub Codespaces (demos only)
Code > Codespaces > Create codespace. In its terminal:

    read -s -p "Groq key: " LLM_API_KEY; export LLM_API_KEY; python babel_app.py

Ports tab > right-click 8000 > Port Visibility > Public. Never commit `.env` or `users.json`.
