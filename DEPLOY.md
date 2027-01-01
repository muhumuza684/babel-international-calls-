# Deploy Babel (Ubuntu server + domain)

1. Server: Ubuntu 22.04/24.04, 1-2 vCPU, 2 GB RAM is enough with STT_BACKEND=groq. Open ports 80 and 443.
2. Domain: point an A record (e.g. babel.yourdomain.com) at the server IP. No domain? A free DuckDNS name works.
3. On the server:  curl -fsSL https://get.docker.com | sh
4. From your PC:   scp -r babel root@SERVER_IP:/opt/
5. On the server:
     cd /opt/babel && cp .env.example .env && nano .env
       (set LLM_API_KEY, ADMIN_KEY, CONTACT_EMAIL, VAPID_SUB)
     sed -i 's/your-domain.example/babel.yourdomain.com/' Caddyfile
     docker compose up -d --build
     docker compose logs -f babel
6. Open https://babel.yourdomain.com on a phone. Admin page: /admin.html (approve top-ups there).
7. Call notifications need this real HTTPS address. iPhone: Share > Add to Home Screen, open from the icon, then
   Me > Turn on call notifications.
8. Data lives in the babel-data volume (users, summaries, top-ups, push keys, daily copies in backups/).
   Also copy it off the server regularly:
     docker run --rm -v babel_babel-data:/data -v /opt/babel:/b alpine tar czf /b/backup-$(date +%F).tgz -C /data .
9. Update: copy the new babel_app.py over the old one, then  docker compose up -d --build
10. Before launch: have the Terms (/terms.html) and Privacy Policy (/privacy.html) reviewed by a lawyer, and check
    whether you must register with Uganda's Personal Data Protection Office.

## Languages
English, Chinese, Kiswahili, French, Arabic, Spanish, Portuguese, Hindi, German, Japanese, Korean, Russian and Turkish
work out of the box (Groq speech recognition + Llama translation + Microsoft voices).
Luganda needs a Sunbird AI account (docs.sunbird.ai): set SUNBIRD_USER and SUNBIRD_PASSWORD (or SUNBIRD_TOKEN) in .env.
Without them Luganda is simply not offered. Translation quality varies by language: test each pair with a native speaker.

## Number readback, glossary, interface text
- Readback: when a sentence contains figures, both people see the figures that were delivered; mismatching digits are flagged,
  and the listener can tap "Numbers not right".
- Glossary: each account keeps its own terms (Me tab). They are applied to translation by the language model and added to
  speech recognition as vocabulary hints. Pairs translated only by Sunbird (e.g. Luganda to Kiswahili) do not use the glossary.
- Interface text: English and Chinese are written by hand. Other languages are generated on first use (and cached in the data
  volume), then can be reviewed and corrected on /admin.html under "Interface text". Ask a native speaker to review each language,
  Luganda especially.
