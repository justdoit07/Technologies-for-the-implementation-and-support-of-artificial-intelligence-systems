FROM python:3.11-slim
WORKDIR /app

ENV PYTHONUNBUFFERED=1 MODEL_PATH=/app/model/model.joblib

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY initdb/init.sql ./initdb/init.sql

COPY tools/verify_feedback.py tools/feedback_quality.sql ./tools/
COPY tests/ ./tests/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
