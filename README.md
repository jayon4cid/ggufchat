# ggufchat

A minimal, local-only terminal chat for small GGUF models, running on Android
through **Termux**. Tuned for the **Pixel 8 Pro** (Google Tensor G3). No
servers, no network, no telemetry.

**No models are bundled.** Copy your own `.gguf` file to the phone.

## Privacy

- No network code in the app. Only `setup.sh` uses the network (pkg and pip).
- No accounts, no logging, no crash reporting.

## Supported models

Only these file-level quantizations are accepted; anything else is rejected at
load with a clear message:

| Accepted | Rejected |
|---|---|
| **Q4_K_M** (recommended), Q4_K_S, Q5_K_M, Q5_K_S, Q4_0, Q4_1, Q5_0, Q5_1 | F32, F16, BF16, Q8_0, Q6_K, Q2_K, Q3_K_*, IQ*, TQ* |

**Size cap:** 3.2 GiB (override with `GGUFCHAT_MAX_GB=4`).

Architectures and chat templates come from llama.cpp, so the usual Llama,
Qwen, Gemma, Phi and Mistral-style models work. Use instruct/chat-tuned models.

Good small models (Q4_K_M sizes):

| Model | Size | Notes |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.4 GB | fastest usable chat model |
| Qwen3-0.6B / 1.7B | 0.4 / 1.1 GB | thinking off by default (`/think on`) |
| Gemma-3-1B-it | 0.8 GB | |
| Llama-3.2-1B-Instruct | 0.8 GB | |
| Qwen2.5-1.5B-Instruct | 1.0 GB | good quality/speed balance |
| Llama-3.2-3B-Instruct | 2.0 GB | best quality that fits comfortably |

## Install (Termux)

```sh
pkg install git
git clone <this repo> ggufchat
cd ggufchat
bash setup.sh
```

`setup.sh` installs Python, clang and cmake, then builds llama-cpp-python with
`-DGGML_NATIVE=ON`, so the kernels use the phone's own CPU features (NEON,
dotprod, i8mm). The build takes 10-30 minutes on a phone. If it fails, the
script stops with an error; there is no other engine to fall back to.

Copy a model into Termux storage (for example from Downloads):

```sh
termux-setup-storage            # once, to allow access to /sdcard
cp /sdcard/Download/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf ~/models/
```

## Run

```sh
python tui/chat_tui.py ~/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
```

Options (`python tui/chat_tui.py -h`):

```
--ctx 2048            context window in tokens
--max-tokens 512      max reply length
--threads N           CPU threads (default 5, see below)
--temp 0.7            0 = greedy / deterministic
--system "..."        system prompt
--think               reasoning on for thinking models (Qwen3)
--plain               line-mode chat without curses
```

TUI keys: `Enter` send, `Esc` stop the reply, `PgUp`/`PgDn` scroll.
Commands: `/new`, `/sys TEXT`, `/temp X`, `/think on|off`, `/stats`, `/quit`.

Sampling defaults: temperature 0.7, top-k 40, top-p 0.95, min-p 0.05,
repeat penalty 1.1 over the last 64 tokens.

## Pixel 8 Pro

The Tensor G3 has one Cortex-X3 prime core, four Cortex-A715 big cores and four
Cortex-A510 efficiency cores. The default is 5 threads, one per big core. The
app does not pin threads to cores; Android's scheduler decides where they run.
Try `--threads 4` too and compare with `/stats`.

Environment variables:

- `GGUFCHAT_FLASH_ATTN=0` - turn off flash attention
- `GGUFCHAT_HISTORY_TURNS` - turns of history kept (default 8)
- `GGUFCHAT_MAX_GB` - model size cap in GiB (default 3.2)
- `GGUFCHAT_LLAMA_LOG=1` - show llama.cpp's own log

## Layout

```
core/      chat.py (templates, sampling, history, limits),
           llamacpp_backend.py (model, vocabulary, forward pass)
tui/       chat_tui.py - curses / plain frontend
setup.sh   Termux installer
```
