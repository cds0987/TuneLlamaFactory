import sys
import subprocess
import importlib.util

REPO_URL = "REPO_URL_PLACEHOLDER"

print("=== LlamaFactory Smoke Test ===")
print(f"Default Python: {sys.version}")

# Step 1: Verify PyTorch (default env)
print("\n[1/4] Checking PyTorch...")
import torch
print(f"  PyTorch version: {torch.__version__}")

# Step 2: Verify GPU — check available AND actually usable
print("\n[2/4] Checking GPU...")
if not torch.cuda.is_available():
    print("  ERROR: No GPU available on Kaggle!")
    sys.exit(1)
print(f"  GPU: {torch.cuda.get_device_name(0)}")
print(f"  CUDA: {torch.version.cuda}")

# Actually run a tensor op to confirm GPU is usable
try:
    x = torch.tensor([1.0, 2.0]).cuda()
    y = (x * x).sum()
    print(f"  GPU tensor test: {y.item()} (expected 5.0) OK")
except Exception as e:
    print(f"  ERROR: GPU not usable — {e}")
    sys.exit(1)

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

# Step 4: Install using conda Python 3.11 (LlamaFactory requires >=3.11)
print("\n[4/4] Installing package with Python 3.11...")

# Use conda to create a fresh 3.11 env and install
install_script = """
conda create -n llama311 python=3.11 -y -q
source activate llama311
pip install --quiet -e /tmp/LlamaFactory
python -c "import importlib.util; assert importlib.util.find_spec('llamafactory'); print('llamafactory: OK')"
"""
result = subprocess.run(
    ["bash", "-c", install_script],
    capture_output=True, text=True, timeout=600,
)
print(result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
if result.returncode != 0:
    print(f"  ERROR:\n{result.stderr[-3000:]}")
    sys.exit(1)
print("  pip install -e .: OK")

print("\n=== ALL SMOKE TESTS PASSED ===")
