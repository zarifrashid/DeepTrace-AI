import json
import urllib.request
from pathlib import Path

boundary = "----DeepTraceTest"
file_path = Path(__file__).resolve().parents[1] / "assets" / "a.png"

parts = [
    f"--{boundary}\r\nContent-Disposition: form-data; name=\"demo_mode\"\r\n\r\ntrue\r\n",
    f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n",
]
data = parts[0].encode() + parts[1].encode() + file_path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()

req = urllib.request.Request(
    "http://127.0.0.1:8000/analyze",
    data=data,
    method="POST",
    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
)
resp = json.loads(urllib.request.urlopen(req).read())
print("analyze:", resp)

report = json.loads(
    urllib.request.urlopen(f"http://127.0.0.1:8000/report/{resp['scan_id']}").read()
)
print("verdict:", report["verdict"], "confidence:", report["confidence"])
