FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt requirements-v2.txt ./
RUN pip install --no-cache-dir -r requirements-v2.txt
COPY . .
RUN useradd -m appuser
USER appuser
EXPOSE 8000 8501
CMD ["uvicorn","api_v2:app","--host","0.0.0.0","--port","8000"]
