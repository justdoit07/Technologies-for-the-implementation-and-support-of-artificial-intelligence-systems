FROM python:3.12.10-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
COPY requirements.txt .
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements.txt
COPY prepare.py .
COPY model/*.json model/
RUN --mount=type=bind,source=model/parts,target=/app/model/parts python prepare.py --weights-only
COPY ml_app/ ml_app/
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health',timeout=4)"
CMD ["uvicorn", "ml_app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
