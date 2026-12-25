FROM python:3.13-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy updated FastAPI application
COPY app.py .

# Copy Random Forest prediction function
COPY fraud_prediction.py .

# Copy trained Random Forest artifacts
COPY models/fraud_detection_model.joblib models/

# Expose FastAPI port
EXPOSE 8000

# Start FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]