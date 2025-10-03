ARG CACHE_BUST=0
# ml-terraform/trainer/Dockerfile
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy pandas seaborn joblib scikit-learn
COPY . /app
# CMD ["python", "/app/train.py"]
