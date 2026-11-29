#!/data/data/com.termux/files/usr/bin/bash
# ggufchat Termux setup. Only this installer touches the network (via pkg/pip);
# the chat app itself never does.
#
#   bash setup_termux.sh                 # llama.cpp backend only (default, fastest, no torch)
#   bash setup_termux.sh --torch         # llama.cpp + the PyTorch engine as well
#   bash setup_termux.sh --no-llamacpp   # PyTorch engine only (skips the 10-30 min build)
#
# The llama.cpp path needs no PyTorch at all: sampling, tokenization and chat
# templates run on numpy / llama.cpp, so the app also starts seconds faster.
set -e

WITH_LLAMACPP=1
WITH_TORCH=0
for a in "$@"; do
    case "$a" in
        --llamacpp) WITH_LLAMACPP=1 ;;      # kept for compatibility; now the default
        --no-llamacpp) WITH_LLAMACPP=0; WITH_TORCH=1 ;;
        --torch) WITH_TORCH=1 ;;
        *) echo "unknown option: $a"; exit 2 ;;
    esac
done

install_torch() {
    # prefer the Termux User Repository build (no compilation); never abort setup
    if pkg install -y tur-repo 2>/dev/null && pkg install -y python-torch 2>/dev/null; then
        echo "installed python-torch from tur-repo"
    else
        echo "tur-repo python-torch unavailable; trying pip"
        pip install torch || echo "PyTorch could not be installed."
    fi
}

echo "== ggufchat Termux setup =="
pkg update -y
pkg install -y python python-numpy

# jinja2 renders each model's own chat template (pure Python, small).
pip install jinja2

if [ "$WITH_LLAMACPP" = 1 ]; then
    echo "== building llama-cpp-python (compiles llama.cpp; can take 10-30 min) =="
    pkg install -y clang cmake ninja binutils
    # -DGGML_NATIVE=ON compiles for this phone's own CPU (NEON, dotprod, i8mm
    # where present); a generic build leaves those kernels out.
    if ! CMAKE_ARGS="-DGGML_NATIVE=ON" pip install --no-cache-dir llama-cpp-python; then
        echo "llama-cpp-python build failed; installing the PyTorch engine instead."
        WITH_TORCH=1
    fi
fi

if [ "$WITH_TORCH" = 1 ]; then
    echo "== installing PyTorch engine =="
    install_torch
fi

echo "== verifying =="
python - <<'EOF'
import numpy
print("numpy", numpy.__version__)
engines = []
try:
    import llama_cpp
    engines.append("llama.cpp")
    print("llama-cpp-python", llama_cpp.__version__, "(fast backend, used by default)")
except Exception:
    print("llama-cpp-python not installed")
try:
    import torch
    engines.append("torch")
    print("torch", torch.__version__, "| fused int8 kernel:", hasattr(torch, "_weight_int8pack_mm"))
except Exception:
    print("torch not installed" + (" (not needed with llama.cpp)" if engines else ""))
try:
    import jinja2; print("jinja2", jinja2.__version__)
except ImportError:
    print("jinja2 missing (built-in chat templates will be used)")
if not engines:
    raise SystemExit("ERROR: no inference engine installed (need llama-cpp-python or torch)")
print("OK - engines:", ", ".join(engines))
EOF

echo
echo "Done. Run:"
echo "  python tui/chat_tui.py /path/to/model-Q4_K_M.gguf"
