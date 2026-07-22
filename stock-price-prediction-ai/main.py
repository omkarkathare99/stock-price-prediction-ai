import os
import sys
import subprocess

if __name__ == "__main__":
    print("[INFO] Launching AI Stock Predictor Web Dashboard...")
    
    # Path to app.py in the same directory
    app_path = os.path.join(os.path.dirname(__file__), "app.py")
    
    # Runs 'python -m streamlit run app.py' programmatically
    subprocess.run([sys.executable, "-m", "streamlit", "run", app_path])
    