# Quick Run — DeepTrace Agent 3 V3 in VS Code on Windows

## 1. Open folder in VS Code

Open this folder:

```text
DeepTrace_Agent3_FULLSTACK_V3_IMPROVED\deeptrace_agent3_temporal
```

Make sure `cli_fullstack.py` is visible in the file list.

## 2. Create folders for your videos

In VS Code Terminal:

```bat
mkdir test_videos
mkdir test_videos\real
mkdir test_videos\fake
```

Put your videos here:

```text
test_videos\real\real1.mp4
test_videos\fake\fake1.mp4
```

## 3. Activate the existing working venv or create a new one

### Fast option: use previous working venv

```bat
C:\Users\Shimanto\Downloads\DeepTrace_Agent3_FULLSTACK_RESEARCH\.venv\Scripts\activate
```

### Clean option: create V3 venv and install once

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install --prefer-binary -r requirements-fullstack.txt
```

## 4. Test fake video

```bat
python cli_fullstack.py --file test_videos\fake\fake1.mp4 --save --allow-fallback --scan-windows 7
```

## 5. Test real video

```bat
python cli_fullstack.py --file test_videos\real\real1.mp4 --save --allow-fallback --scan-windows 7
```

## 6. Faster run if your PC is slow

This disables the extra face-crop transformer pass but still keeps face-ROI and V3 fusion:

```bat
python cli_fullstack.py --file test_videos\fake\fake1.mp4 --save --allow-fallback --scan-windows 5 --no-face-crop-transformer
```

## Score guide

```text
0.00–0.39 = LOW temporal suspicion
0.40–0.64 = MODERATE temporal suspicion
0.65–1.00 = HIGH temporal suspicion
```

Outputs are saved in:

```text
outputs
```
