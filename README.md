# ggufchat

A minimal, local-only LLM chat client. No servers, no network, no telemetry.
One Python engine core, two frontends:

- **Termux TUI** - curses chat interface running on your Android phone.
- **Android app** - Kotlin + Chaquopy (embedded Python) with a plain chat UI.

PyTorch (CPU) is the backend. GGUF is the only supported model format.
**No models are bundled** - you import your own `.gguf` file.

## Privacy / local-only guarantees

- Zero network code: no `requests`, no sockets, no URLs anywhere in the app.
- The Android manifest declares **no permissions at all** (not even INTERNET).
  Model files are picked with the system file picker (SAF).
- The TUI never opens a socket; model loading and inference are pure local
  file reads plus CPU math.
- No accounts, no logging, no crash reporting.

## Supported models

GGUF files using the `llama` or `qwen2` architecture with these quantizations:

| OK | Not supported |
|---|---|
| F32, F16, Q4_0, Q8_0 | IQ* quants |
| Q4_K_S, Q4_K_M, Q5_K_S, Q5_K_M, Q6_K | Q2_K, Q3_K |

Tokenizers: Llama SPM and GPT-2 byte-level BPE (covers llama/mistral/qwen2
family exports).

Recommended small chat-tuned GGUFs (bring your own, keep <= 4 GB):
- SmolLM2-135M-Instruct / SmolLM2-360M-Instruct (Q8_0 or Q6_K)
- Qwen2.5-0.5B-Instruct (Q4_K_M, ~0.4 GB)
- Qwen2.5-1.5B-Instruct (Q4_K_M, ~1.1 GB)
- Llama-3.2-1B-Instruct / 3B-Instruct (Q4_K_M)

Chat-tuned instruct models are strongly recommended; raw base models ramble.

## 4 GB budget optimizations

The engine is tuned for mobile models up to 4 GB:

- Quantized tensors stay packed in RAM; dequantization happens per matmul, so
  a Q4_K_M file occupies roughly its file size, not its fp32 size.
- Dequantized fp32 results are memoized only for small tensors and only within
  a 512 MB cache budget.
- KV cache is fp16 and right-sized to the actual prompt + generation length.
- Context is capped at 1024 tokens regardless of what the model declares.
- Embedding/output tables materialize to fp16 only if <= 192 MB, otherwise
  rows are dequantized on lookup.
- Chat history is capped at 8 turns (trims to the last 4).

## Termux TUI

In Termux:

```sh
pkg install git
git clone <this repo> ggufchat
cd ggufchat
bash setup_termux.sh
python tui/chat_tui.py /path/to/model.gguf [max_new_tokens]
```

Or with a proot distro if `python-torch` is unavailable in tur-repo:

```sh
pkg install proot-distro
proot-distro install ubuntu
proot-distro login ubuntu
# inside: apt install python3-pip; pip3 install torch --index-url https://download.pytorch.org/whl/cpu
```

TUI keys: `Enter` send, `PgUp`/`PgDn` scroll, `/new` reset chat, `/quit` exit.

## Android app

Build requirements on your computer: Android Studio (or Gradle 7.4.2 +
Android SDK 32, build tools), JDK 11, and **Python 3.8** available as
`python3.8` on the build machine (Chaquopy uses it to resolve pip packages).

```sh
cd android
gradle wrapper --gradle-version 7.4.2   # or open in Android Studio
./gradlew assembleDebug                 # APK at app/build/outputs/apk/debug/
```

On the phone:

1. Install the APK ("install unknown apps" permission is Android's own prompt
   for sideloading, not an app permission).
2. Tap **Load model** and pick your `.gguf` file (any file manager).
3. Chat. Everything runs on-device.

The app keeps a single imported copy of the model in its private storage;
you can clear it anytime via Android's "clear data".

## Layout

```
core/      shared engine: gguf.py (parser/dequant), model.py (llama+qwen2),
           tokenizer.py (SPM + byte-BPE), chat.py (chat loop/streaming)
tui/       chat_tui.py - curses frontend (Termux)
android/   Kotlin + Chaquopy app project
setup_termux.sh
```
