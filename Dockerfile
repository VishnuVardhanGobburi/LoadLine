FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY loadline ./loadline
COPY app ./app
COPY scripts ./scripts
COPY model_repository ./model_repository
COPY models/loadline_api_model.joblib ./models/loadline_api_model.joblib
COPY models/api_metrics.json ./models/api_metrics.json
COPY data/pjm_api_hourly.csv ./data/pjm_api_hourly.csv

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
