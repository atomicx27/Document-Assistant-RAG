FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501 8000

# Default to Streamlit UI; override CMD to run FastAPI (`uvicorn api:app --host 0.0.0.0 --port 8000`)
CMD ["streamlit", "run", "chat.py", "--server.port=8501", "--server.address=0.0.0.0"]
