# Used by Hugging Face Spaces (SDK: Docker). Also works anywhere Docker runs.
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "gunicorn server:app --bind 0.0.0.0:${PORT} --workers 2 --timeout 120"]
