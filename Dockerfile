# SleepWise: Flask app + saved scikit-learn model, served by Gunicorn.
# Python 3.13 matches the version the model was trained and saved with.
FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install dependencies first so this layer is cached when only code changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code, saved model and the data files the app reads at start-up
COPY . .

# Run as a normal user, not root
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 5000

# Uses $PORT when the host sets one (e.g. Render), otherwise 5000
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --timeout 60 app.main:app"]
