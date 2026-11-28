#!/data/data/com.termux/files/usr/bin/bash
# ggufchat Termux setup - local only, nothing here talks to a server
# after install. This script itself only downloads packages via Termux's
# own package manager.
set -e

echo "== ggufchat Termux setup =="

pkg update -y
pkg install -y python python-numpy

# torch: prefer the Termux User Repository build (no compilation)
if pkg install -y tur-repo 2>/dev/null && pkg install -y python-torch 2>/dev/null; then
    echo "installed python-torch from tur-repo"
else
    echo "tur-repo python-torch unavailable; trying pip (CPU wheel)"
    pip install torch --index-url https://download.pytorch.org/whl/cpu
fi

echo "== verifying =="
python - <<'EOF'
import numpy, torch
print("numpy", numpy.__version__)
print("torch", torch.__version__)
print("OK")
EOF

echo
echo "Done. Run the TUI with:"
echo "  python tui/chat_tui.py /path/to/model.gguf"
