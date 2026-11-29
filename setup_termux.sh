#!/data/data/com.termux/files/usr/bin/bash
# ggufchat Termux setup. Only this installer touches the network (via pkg/pip);
# the chat app itself never does.
#
#   bash setup_termux.sh                 # llama.cpp backend (default, fastest)
#   bash setup_termux.sh --no-llamacpp   # PyTorch engine only (skips the 10-30 min build)
set -e

WITH_LLAMACPP=1
for a in "$@"; do
    case "$a" in
        --llamacpp) WITH_LLAMACPP=1 ;;      # kept for compatibility; now the default
        --no-llamacpp) WITH_LLAMACPP=0 ;;
        *) echo "unknown option: $a"; exit 2 ;;
    esac
done

echo "== ggufchat Termux setup =="
pkg update -y
pkg install -y python python-numpy

# torch: prefer the Termux User Repository build (no compilation)
if pkg install -y tur-repo 2>/dev/null && pkg install -y python-torch 2>/dev/null; then
    echo "installed python-torch from tur-repo"
else
    echo "tur-repo python-torch unavailable; trying pip"
    pip install torch
fi

# jinja2 renders each model's own chat template (pure Python, small).
pip install jinja2

if [ "$WITH_LLAMACPP" = 1 ]; then
    echo "== building llama-cpp-python (compiles llama.cpp; can take 10-30 min) =="
    pkg install -y clang cmake ninja binutils
    # -DGGML_NATIVE=ON compiles for this phone's own CPU (NEON, dotprod, i8mm
    # where present); a generic build leaves those kernels out.
    CMAKE_ARGS="-DGGML_NATIVE=ON" pip install --no-cache-dir llama-cpp-python || {
        echo "llama-cpp-python build failed; the PyTorch engine still works."
    }
fi

echo "== verifying =="
python - <<'EOF'
import numpy, torch
print("numpy", numpy.__version__)
print("torch", torch.__version__, "| fused int8 kernel:", hasattr(torch, "_weight_int8pack_mm"))
try:
    import jinja2; print("jinja2", jinja2.__version__)
except ImportError:
    print("jinja2 missing (built-in chat templates will be used)")
try:
    import llama_cpp; print("llama-cpp-python", llama_cpp.__version__, "(fast backend active)")
except Exception:
    print("llama-cpp-python not installed (PyTorch engine will be used)")
print("OK")
EOF

echo
echo "Done. Run:"
echo "  python tui/chat_tui.py /path/to/model-Q4_K_M.gguf"
