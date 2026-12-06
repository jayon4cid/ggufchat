#!/data/data/com.termux/files/usr/bin/bash
# ggufchat setup for Termux on Android (built for the Pixel 8 Pro, Tensor G3).
# Only this installer touches the network (via pkg and pip); the chat app
# itself never does.
#
#   bash setup.sh            # CPU build (default, recommended)
#   bash setup.sh --vulkan   # experimental: also build llama.cpp's Vulkan GPU backend
#                            # (Mali-G715). Not proven faster than the CPU on a
#                            # Pixel 8 Pro; compare with --gpu-layers 0 vs 99.
#
# Installs llama-cpp-python compiled for this phone's CPU (-DGGML_NATIVE=ON
# enables the Cortex-X3 / A715 dotprod and i8mm kernels). That is the only
# inference engine; PyTorch is not used.
set -e

WITH_VULKAN=0
for a in "$@"; do
    case "$a" in
        --vulkan) WITH_VULKAN=1 ;;
        *) echo "unknown option: $a (use --vulkan or nothing)" >&2; exit 2 ;;
    esac
done

if ! command -v pkg >/dev/null 2>&1 || [ ! -d /data/data/com.termux ]; then
    echo "ERROR: this installer is for Termux on Android only." >&2
    exit 1
fi

echo "== ggufchat setup (Termux) =="
pkg update -y
pkg install -y python python-numpy clang cmake ninja binutils

# jinja2 renders each model's own chat template (pure Python, small).
pip install jinja2

build_cpu() {
    CMAKE_ARGS="-DGGML_NATIVE=ON" pip install --no-cache-dir --force-reinstall --no-deps llama-cpp-python
}

echo "== building llama-cpp-python (compiles llama.cpp; can take 10-30 min) =="
# --force-reinstall rebuilds even if an older build is installed (e.g. when
# switching to --vulkan); --no-deps keeps pip from replacing Termux's numpy.
BUILT=0
if [ "$WITH_VULKAN" = 1 ]; then
    echo "== Vulkan requested: installing Vulkan build tools (best effort) =="
    # Package names differ between Termux repos; missing ones are skipped.
    # If the build fails, check with: pkg search vulkan ; pkg search shaderc
    for p in vulkan-headers vulkan-loader-android shaderc; do
        pkg install -y "$p" || echo "  (package $p not available, skipped)"
    done
    if CMAKE_ARGS="-DGGML_NATIVE=ON -DGGML_VULKAN=ON" \
            pip install --no-cache-dir --force-reinstall --no-deps llama-cpp-python; then
        BUILT=1
    else
        echo "Vulkan build failed; building the CPU-only version instead."
    fi
fi
if [ "$BUILT" = 0 ] && ! build_cpu; then
    echo "ERROR: llama-cpp-python failed to build. Check the compiler output above," >&2
    echo "then re-run this script. There is no fallback engine." >&2
    exit 1
fi
# now let pip add any pure-Python dependencies that are still missing
pip install llama-cpp-python

# Python 3.13+ on Android reports sys.platform == "android", which
# llama-cpp-python's library loader rejects ("Unsupported platform"). Teach the
# installed loader that Android loads the same .so files as Linux.
echo "== patching llama-cpp-python for Android =="
python - <<'EOF'
import importlib.util, os
pkg = os.path.dirname(importlib.util.find_spec("llama_cpp").origin)   # does not import it
path = os.path.join(pkg, "_ctypes_extensions.py")
src = open(path).read()
old = 'sys.platform.startswith("linux") or sys.platform.startswith("freebsd")'
new = 'sys.platform.startswith(("linux", "freebsd", "android"))'
if old in src:
    open(path, "w").write(src.replace(old, new))
    print("patched", path)
elif '"android"' in src:
    print("already supports Android")
else:
    print("WARNING: loader code changed; not patched:", path)
EOF

echo "== verifying =="
python - <<'EOF'
import numpy
print("numpy", numpy.__version__)
import llama_cpp
print("llama-cpp-python", llama_cpp.__version__)
info = llama_cpp.llama_print_system_info().decode("utf-8", "replace")
print("llama.cpp CPU features:", info.strip())
for feat in ("DOTPROD", "MATMUL_INT8"):
    print("  %-12s %s" % (feat, "yes" if (feat + " = 1") in info else "not reported (see the line above)"))
print("  GPU offload ", "yes (Vulkan)" if llama_cpp.llama_supports_gpu_offload() else "no (CPU build)")
try:
    import jinja2; print("jinja2", jinja2.__version__)
except ImportError:
    print("jinja2 missing (built-in chat templates will be used)")
print("OK")
EOF

echo
echo "Done. Run:"
echo "  python tui/chat_tui.py /path/to/model-Q4_K_M.gguf"
