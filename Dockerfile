FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi "uvicorn[standard]" openai edge-tts webrtcvad-wheels scipy numpy python-dotenv pydantic pywebpush aiohttp
ARG LOCAL_STT=0
RUN if [ "$LOCAL_STT" = "1" ]; then pip install --no-cache-dir faster-whisper; fi
COPY babel_app.py .
ENV DATA_DIR=/data PORT=8000
CMD ["python", "babel_app.py"]
