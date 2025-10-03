FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir seaborn pandas

COPY extract.py /app/extract.py

# Por defecto no sirve quedarse corriendo; Terraform ya pone must_run=false.
