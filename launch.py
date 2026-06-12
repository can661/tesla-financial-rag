"""Keep-alive Streamlit launcher."""
import subprocess, sys, time, socket, os
from pathlib import Path

PROJECT_DIR = str(Path(__file__).resolve().parent)

# Ensure single-threaded BLAS/PyTorch to prevent segfaults
env = os.environ.copy()
env.setdefault("OMP_NUM_THREADS", "1")
env.setdefault("MKL_NUM_THREADS", "1")
env.setdefault("HF_HUB_OFFLINE", "1")
env.setdefault("TRANSFORMERS_OFFLINE", "1")

# Start streamlit in background
proc = subprocess.Popen(
    [sys.executable, "-m", "streamlit", "run", "app.py",
     "--server.port", "7860", "--server.address", "127.0.0.1",
     "--server.headless", "true"],
    cwd=PROJECT_DIR,
    env=env,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)

# Wait for port to become available
for _ in range(30):
    try:
        s = socket.socket()
        s.connect(("127.0.0.1", 7860))
        s.close()
        print("SERVER READY on http://127.0.0.1:7860")
        break
    except Exception:
        time.sleep(1)
else:
    print("TIMEOUT: Server did not start")
    proc.kill()
    sys.exit(1)

# Keep script alive to prevent sandbox from killing the server
try:
    while True:
        time.sleep(60)
except KeyboardInterrupt:
    proc.kill()
