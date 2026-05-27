import sys
import subprocess
import importlib.util

REPO_URL = "REPO_URL_PLACEHOLDER"

print("=== LlamaFactory Smoke Test ===")

# Step 1: Verify PyTorch
print("\n[1/4] Checking PyTorch...")
import torch
print(f"  PyTorch version: {torch.__version__}")

# Step 2: Verify GPU
print("\n[2/4] Checking GPU...")
if not torch.cuda.is_available():
    print("  ERROR: No GPU available on Kaggle!")
    sys.exit(1)
print(f"  GPU: {torch.cuda.get_device_name(0)}")
print(f"  CUDA: {torch.version.cuda}")

# Step 3: Clone repo
print("\n[3/4] Cloning repo...")
result = subprocess.run(
    ["git", "clone", "--depth=1", REPO_URL, "/tmp/LlamaFactory"],
    capture_output=True, text=True, timeout=120,
)
if result.returncode != 0:
    print(f"  ERROR: {result.stderr}")
    sys.exit(1)
print("  Clone: OK")

# Step 4: Install package
print("\n[4/4] Installing package...")
result = subprocess.run(
    [sys.executable, "-m", "pip", "install", "--quiet", "-e", "."],
    cwd="/tmp/LlamaFactory",
    capture_output=True, text=True, timeout=300,
)
if result.returncode != 0:
    print(f"  ERROR:\n{result.stderr[-3000:]}")
    sys.exit(1)
print("  pip install -e .: OK")

if importlib.util.find_spec("llamafactory") is None:
    print("  ERROR: llamafactory module not importable after install")
    sys.exit(1)
print("  import llamafactory: OK")

print("\n=== ALL SMOKE TESTS PASSED ===")
