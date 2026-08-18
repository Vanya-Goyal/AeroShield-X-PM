FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Expose Streamlit default port
EXPOSE 8501

# Run application
CMD ["streamlit", "run", "aeroshield_dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
