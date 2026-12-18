FROM python:3.12-slim
RUN pip install --no-cache-dir --default-timeout=300 onnxruntime==1.32.0 pillow==13.0.0 numpy==2.5.5
COPY server.py evaluate.py /app/
# Weights are not in the image: mount the model folder at /model.
ENV PORT=8080 PYTHONUNBUFFERED=1 ORT_DISABLE_TELEMETRY=1
EXPOSE 8080
USER nobody
HEALTHCHECK --interval=30s --timeout=3s CMD ["python", "-c", "import os,urllib.request;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz',timeout=2)"]
CMD ["python", "/app/server.py"]
