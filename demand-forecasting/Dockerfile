FROM python:3.13-slim

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app.py .
COPY data/series.csv data/series.csv
COPY reports/forecasts.csv reports/forecasts.csv
COPY models/model_info.json models/model_info.json

EXPOSE 5001

CMD ["gunicorn", "--bind", "0.0.0.0:5001", "--workers", "2", "app:app"]
