# Збирається з кореня проєкту: docker build -f ui/Dockerfile .
FROM python:3.13-slim

WORKDIR /app
RUN pip install --no-cache-dir streamlit==1.66.0 pandas==3.0.6 numpy==2.5.4 requests==2.34.2

COPY data/ data/
COPY reports/ reports/
COPY ui/ ui/

EXPOSE 8502
CMD ["streamlit", "run", "ui/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8502", "--server.headless=true"]
