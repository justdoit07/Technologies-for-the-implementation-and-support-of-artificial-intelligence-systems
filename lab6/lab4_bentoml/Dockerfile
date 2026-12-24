FROM python:3.12.10-slim-bookworm
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements-fastapi.txt .
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements-fastapi.txt
COPY app/ ./app/
COPY model/model.joblib ./model/model.joblib
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
