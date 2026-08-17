import socket
import subprocess
import sys
import os

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def get_local_ip():
    """Retrieve the primary local IPv4 address of this machine."""
    try:
        # Create a dummy UDP socket to determine the routing interface IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"

def main():
    ip_address = get_local_ip()
    port = 8501
    network_url = f"http://{ip_address}:{port}"
    local_url = f"http://localhost:{port}"

    print("=" * 70, flush=True)
    print(" STUDYPREP - LOCAL NETWORK SHARING LAUNCHER", flush=True)
    print("=" * 70, flush=True)
    print(f"\n TO RUN / ACCESS THIS APP ON ANOTHER DEVICE (Phone, Tablet, Laptop):", flush=True)
    print(f"    1. Make sure the other device is connected to the SAME Wi-Fi network.", flush=True)
    print(f"    2. Open any web browser (Chrome, Safari, Edge) on that device.", flush=True)
    print(f"    3. Enter this URL into the browser address bar:\n", flush=True)
    print(f"       >> {network_url} <<\n", flush=True)
    print(f" Local Access on this computer: {local_url}", flush=True)
    print("=" * 70, flush=True)
    print("\nStarting STUDYPREP Streamlit Server...\n", flush=True)

    os.environ["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--server.port", str(port)]
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\nSTUDYPREP Server stopped successfully.", flush=True)

if __name__ == "__main__":
    main()
