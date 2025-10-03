FROM python:3.11-slim
WORKDIR /data
EXPOSE 8000
# Sirve /data con índice de directorio
CMD ["python", "-m", "http.server", "8000", "--directory", "/data"]
