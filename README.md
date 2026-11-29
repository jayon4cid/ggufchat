# ggufchat

A minimal, local-only LLM chat client for **small 4-bit to Q5_K_M GGUF chat
models** (best with **Q4_K_M**, up to ~3 GB). No servers, no network, no telemetry.
One Python engine core, two frontends:

- **Termux TUI** - curses chat interface running on your Android phone (or any Linux).
- **Android app** - Kotlin + Chaquopy (embedded Python) with a plain chat UI.

**No models are bundled** - you import your own `.gguf` file.

## Privacy / local-only guarantees

- Zero network code in the app: no `requests`, no sockets, no URLs.
- The Android manifest declares **no permissions at all** (not even INTERNET).
  Model files are picked with the system file picker (SAF).
- Model loading and inference are local file reads plus CPU math.
- No accounts, no logging, no crash reporting.

## Supported models

**Quantization (file level)** - only these are accepted; anything else is
rejected at load with a clear message:

| Accepted | Rejected |
|---|---|
| **Q4_K_M** (recommended), Q4_K_S, Q5_K_M, Q5_K_S, Q4_0, Q4_1, Q5_0, Q5_1 | F32, F16, BF16, Q8_0, Q6_K, Q2_K, Q3_K_*, IQ*, TQ* |

Inside those files llama.cpp mixes tensor types (a Q4_K_M file contains Q4_K,
Q6_K, often Q5_0/Q8_0, and F32 tensors); all of them are decoded bit-exactly.

**Size cap:** 3.2 GiB (override with `GGUFCHAT_MAX_GB=4`).

**Architectures:** `llama` (Llama 3.x / 2, SmolLM2, TinyLlama), `qwen2`
(Qwen2 / 2.5), `qwen3`, `phi3` (Phi-3 / 3.5-mini), `gemma2`, `gemma3` (text).

**Tokenizers:** byte-level BPE (llama3 / qwen2 / smollm / gpt2 pre-tokenizers)
and SentencePiece with byte fallback - token-for-token identical to llama.cpp
on the test set.

**Chat templates:** the model's own GGUF chat template is rendered with
`jinja2` (sandboxed) when installed; otherwise built-in ChatML / Llama 3 /
Gemma / Phi-3 / Zephyr / Llama 2 formats are used.

Good small chat models (Q4_K_M sizes):

| Model | Size | Notes |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.4 GB | fastest usable chat model |
| Qwen3-0.6B / 1.7B | 0.4 / 1.1 GB | thinking off by default (`/think on`) |
| Gemma-3-1B-it | 0.8 GB | |
| Llama-3.2-1B-Instruct | 0.8 GB | |
| Qwen2.5-1.5B-Instruct | 1.0 GB | good quality/speed balance |
| Gemma-2-2B-it | 1.7 GB | |
| Llama-3.2-3B-Instruct / Qwen2.5-3B-Instruct | 2.0 GB | best quality that fits |
| Phi-3.5-mini-instruct | 2.4 GB | |

Use instruct/chat-tuned models; base models ramble.

## How it is fast

Two interchangeable forward-pass backends share one tokenizer, template engine,
sampler and KV-cache manager, so replies are the same apart from tiny
numerical differences:

1. **llama.cpp** (default on Termux; used automatically when
   `llama-cpp-python` is installed): hand-tuned NEON kernels run Q4_K/Q5_K
   weights directly, flash attention on. **Needs no PyTorch at all** - sampling
   runs on numpy and prompts are tokenized by llama.cpp's own C++ tokenizer, so
   the app starts in well under a second plus model load (importing torch alone
   took ~3 s in tests). Also runs architectures the PyTorch engine doesn't
   know, as long as llama.cpp does.
2. **PyTorch** (optional; used by the Android app, or with `--backend torch`):
   - Weights are dequantized **once** at load and kept resident as **int8 with
     one scale per row**, multiplied by torch's fused int8 kernel
     (`_weight_int8pack_mm`): ~1 byte/param in RAM. The old engine
     re-dequantized every weight to fp32 on every token (~9x slower).
   - The kernel and activation dtype (bf16/fp32) are chosen at startup by a
     short benchmark + numerical self-test, so it adapts to the phone's CPU.
     Long prompts use a GEMM path when that is faster on the CPU.
   - Loading reads bounded chunks (no full-file mmap), keeping peak RAM low.
   - Without the fused kernel (old torch), weights stay float if they fit in
     RAM, otherwise int8 dequantized per matmul (slow but works).
   - Q/K/V and gate/up projections are stacked into single matrices at load
     (fewer, larger matmuls; exact thanks to per-row scales).
   - KV cache kept in fp32 when it fits in 512 MB (no per-step conversion,
     faster at long context), fp16 otherwise (`GGUFCHAT_KV=f16|f32`).
   - `--cache` stores the converted int8 weights on disk: a 1B model then
     loads in ~2 s instead of ~9 s (costs ~1 byte/param of storage; delete
     `~/.cache/ggufchat` to reclaim it).
3. Both backends: **KV cache reused across turns** - a follow-up message
   only processes its new tokens; GQA without K/V copies; uses only the fast
   cores on big.LITTLE phones (`GGUFCHAT_THREADS` to override).

Default context is 2048 tokens (`--ctx`). Old turns are dropped when the
conversation no longer fits.

### Measured (4-vCPU x86 cloud VM - phones will differ)

Accuracy vs llama.cpp on the same tokens (`tests/verify.py`, default int8 mode):

| Model | KL vs llama.cpp | ppl llama.cpp | ppl ggufchat |
|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M | 0.008 | 6.16 | 6.22 |
| Qwen2.5-0.5B Q5_K_M | 0.008 | 5.87 | 5.83 |
| Qwen2.5-0.5B Q4_0 | 0.005 | 6.17 | 6.09 |
| Qwen3-0.6B Q4_K_M | 0.019 | 9.63 | 9.35 |
| Llama-3.2-1B Q4_K_M | 0.005 | 6.07 | 6.06 |
| Gemma-3-1B Q4_K_M | 0.016 | 17.04 | 17.07 |
| TinyLlama-1.1B Q4_K_M | 0.005 | 9.05 | 8.92 |

For scale: Q4_K_M itself typically sits at KL ~0.03-0.05 from the F16 model,
so the engine's own error is small next to the quantization's. llama.cpp also
quantizes activations to 8 bits, so it is not an exact reference either.

Speed (decode tok/s, 4 threads):

| Model | llama.cpp backend | PyTorch int8 backend |
|---|---|---|
| Qwen2.5-0.5B Q4_K_M | ~47 | ~25 |
| Gemma-3-1B Q4_K_M | ~20 | ~13 |
| Llama-3.2-1B Q4_K_M | ~20-25 | ~15 |
| Llama-3.2-3B Q5_K_M | ~6-7 | ~7 |

Startup with llama.cpp and no torch: Qwen2.5-0.5B ready in ~0.5 s once the
file is in the page cache. Tested and rejected for speed: an 8-bit KV cache
in llama.cpp (prompt processing ~2x slower, no decode gain) and a 512 batch
(no difference vs 256). On ARM phones llama.cpp's i8mm/dotprod kernels should
widen its lead; PyTorch's int8 kernel is less tuned there.
Peak RAM: Llama-3.2-1B 1.6 GB, Llama-3.2-3B Q5_K_M 3.6 GB.

## Termux TUI

```sh
pkg install git
git clone <this repo> ggufchat
cd ggufchat
bash setup_termux.sh                 # default: llama.cpp backend only, no PyTorch
bash setup_termux.sh --torch         # also install the PyTorch engine
bash setup_termux.sh --no-llamacpp   # PyTorch engine only (skips the long build)
python tui/chat_tui.py /path/to/model-Q4_K_M.gguf
```

By default the script compiles llama.cpp from source through pip with
`-DGGML_NATIVE=ON`, so its kernels use your phone's own CPU features (NEON,
dotprod, i8mm where present). It needs clang/cmake (the script installs them)
and can take 10-30 minutes on a phone. If the build fails, the script installs
the PyTorch engine instead. The TUI picks llama.cpp automatically when it is installed
(`--backend torch` forces the PyTorch engine). llama.cpp runs with flash
attention on (`GGUFCHAT_FLASH_ATTN=0` turns it off); in tests it read prompts
~60% faster with identical replies.

Options (`python tui/chat_tui.py -h`):

```
--ctx 2048            context window
--max-tokens 512      max reply length
--backend auto|torch|llamacpp
--weights auto|int8|bf16|f16|f32   torch weights (f32 = exact, 4x RAM)
--threads N           default: fast cores only
--temp 0.7            0 = greedy/deterministic
--system "..."        system prompt
--think               reasoning on for thinking models (Qwen3)
--cache [DIR]         keep converted weights on disk for fast reloads
--plain               line-mode chat, no curses
```

TUI keys: `Enter` send, `Esc` stop the reply, `PgUp`/`PgDn` scroll.
Commands: `/new`, `/sys TEXT`, `/temp X`, `/think on|off`, `/stats`, `/quit`.
The status lines show the model, quant, backend and the last reply's speed.

Sampling defaults: temperature 0.7, top-k 40, top-p 0.95, min-p 0.05,
repeat penalty 1.1 over the last 64 tokens.

Environment variables: `GGUFCHAT_BACKEND`, `GGUFCHAT_WEIGHTS`,
`GGUFCHAT_THREADS`, `GGUFCHAT_MAX_GB`, `GGUFCHAT_KV`, `GGUFCHAT_CACHE`,
`GGUFCHAT_HISTORY_TURNS` (default 8), `GGUFCHAT_FLASH_ATTN` (default 1)
(weight cache dir), `GGUFCHAT_LLAMA_LOG=1` (show llama.cpp's own log).

History: at most 8 turns (your message + reply) are remembered
(`GGUFCHAT_HISTORY_TURNS`). When a 9th is added the oldest turns are dropped in
one batch, back to 4, and freed from memory. Dropping turns one at a time would
change the start of the prompt every turn and force the model to re-read the
whole conversation; trimming in batches keeps the KV cache reusable on the other
turns. `/new` clears everything.

Chat details: control-token text typed by the user (e.g. `<|im_end|>`) is
neutralized so it cannot break the conversation format; a message too long
for the context is shortened (keeping its end) instead of cutting the
template apart; the oldest turns are dropped when the history no longer fits.
For reasoning models the `<think>` section is hidden and the status line shows
"thinking...".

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

1. Install the APK ("install unknown apps" is Android's own sideloading
   prompt, not an app permission).
2. Tap **Load model** and pick your `.gguf` file (any file manager). Files
   over 3.2 GB or with an unsupported quantization are rejected.
3. Chat. Replies stream token by token; **Stop** ends a reply early.

The app keeps a single imported copy of the model in its private storage;
clear it anytime via Android's "clear data".

Limitation: Chaquopy ships torch 1.8.1, which has no fused int8 kernel, so the
app uses float32 weights when they fit in RAM and slower per-matmul int8
otherwise. For the best speed use the Termux TUI (newer torch or llama.cpp).
The engine is tested on Python 3.8 + torch 1.8.1 as well as current versions.

## Verifying accuracy yourself

```sh
python -m venv venv && . venv/bin/activate
pip install torch numpy jinja2 gguf llama-cpp-python
python tests/verify.py model-Q4_K_M.gguf
```

Checks dequantization against gguf-py (expect error 0), tokenization against
llama.cpp (expect 0 mismatches) and logits against llama.cpp (KL, top-1, ppl).

## Layout

```
core/      gguf.py (reader, quant gate, dequant), model.py (transformer, kernels),
           tokenizer.py (BPE + SPM), chat.py (templates, sampling, session),
           llamacpp_backend.py (optional llama.cpp forward pass)
tui/       chat_tui.py - curses / plain frontend (Termux)
android/   Kotlin + Chaquopy app project
tests/     verify.py - accuracy checks vs gguf-py and llama.cpp
setup_termux.sh
```
