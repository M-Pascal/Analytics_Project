"""Start the SleepWise development server: python run.py"""
from app.main import app

if __name__ == "__main__":
    # debug=False so error details are never shown to users
    app.run(host="127.0.0.1", port=5000, debug=False)
