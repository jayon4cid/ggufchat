#!/usr/bin/env python3
"""ggufchat TUI - curses chat for local 4-bit..Q5_K_M GGUF models (Termux/Linux).

Fully offline.  Keys / commands:
  Enter           send message
  Esc             stop the reply being generated
  PgUp / PgDn     scroll transcript
  /new            start a new conversation (clears history)
  /sys TEXT       set the system prompt ("/sys" alone clears it)
  /temp X         sampling temperature (0 = greedy / deterministic)
  /think on|off   reasoning mode for thinking models (Qwen3); default off = faster
  /stats          show speed of the last reply
  /quit           exit

Use --plain for a simple line-mode chat without curses.
"""
import argparse
import os
import queue
import sys
import threading
import time
import unicodedata

_CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core")
sys.path.insert(0, os.path.abspath(_CORE))

import chat  # noqa: E402

POLL_MS = 50
SCROLL = 5


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Local GGUF chat (4-bit to Q5_K_M models, <= ~3 GB).")
    ap.add_argument("model", help="path to a .gguf file (Q4_K_M recommended)")
    ap.add_argument("max_tokens_pos", nargs="?", type=int, help=argparse.SUPPRESS)  # legacy positional
    ap.add_argument("--max-tokens", type=int, default=chat.MAX_NEW_TOKENS, help="max reply length (default %(default)s)")
    ap.add_argument("--ctx", type=int, default=chat.DEFAULT_CTX, help="context window in tokens (default %(default)s)")
    ap.add_argument("--backend", default=os.environ.get("GGUFCHAT_BACKEND", "auto"), choices=chat.BACKENDS,
                    help="auto = llama.cpp if llama-cpp-python is installed, else torch")
    ap.add_argument("--weights", default="auto", choices=("auto", "int8", "bf16", "f16", "f32"),
                    help="torch backend weight precision (auto = int8, fastest; f32 = exact)")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: fast cores)")
    ap.add_argument("--temp", type=float, default=None, help="temperature (0 = greedy)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--system", default=None, help="system prompt")
    ap.add_argument("--think", action="store_true", help="enable reasoning for thinking models")
    ap.add_argument("--cache", nargs="?", const="~/.cache/ggufchat", default=None, metavar="DIR",
                    help="torch backend: keep converted weights on disk for fast reloads "
                         "(uses ~1 byte/param of storage; default dir ~/.cache/ggufchat)")
    ap.add_argument("--plain", action="store_true", help="line-mode chat without curses")
    a = ap.parse_args(argv)
    if a.max_tokens_pos:
        a.max_tokens = a.max_tokens_pos
    return a


def load(args, log=None):
    info = chat.load_model(args.model, n_ctx=args.ctx, weights=args.weights, threads=args.threads,
                           backend=args.backend, log=log, cache_dir=args.cache)
    if args.temp is not None:
        chat.configure(temperature=args.temp)
    if args.seed is not None:
        chat.configure(seed=args.seed)
    if args.system is not None:
        chat.set_system(args.system)
    if args.think:
        chat.configure(thinking=True)
    return info


def command(cmd):
    """Handle a /command. Returns a message string, or None if not a command."""
    if cmd == "/new":
        chat.reset()
        return "new conversation"
    if cmd == "/stats":
        return chat.stats() or "no reply yet"
    if cmd == "/sys" or cmd.startswith("/sys "):
        chat.set_system(cmd[5:].strip())
        chat.reset()
        return "system prompt set; new conversation"
    if cmd.startswith("/temp"):
        try:
            chat.configure(temperature=float(cmd.split()[1]))
            return "temperature %s" % cmd.split()[1]
        except (IndexError, ValueError):
            return "usage: /temp 0.7"
    if cmd.startswith("/think"):
        on = cmd.split()[1:] == ["on"]
        chat.configure(thinking=on)
        return "thinking %s" % ("on" if on else "off")
    return None


# ---------------------------------------------------------------------------
# plain line mode
# ---------------------------------------------------------------------------

def run_plain(args):
    print("ggufchat - local only. Loading %s ..." % os.path.basename(args.model), flush=True)
    t = time.time()
    try:
        info = load(args, log=lambda m: print("  " + m, flush=True))
    except Exception as e:
        print("load failed: %s" % e)
        return 1
    print("loaded in %.1fs: %s\n(%s)" % (time.time() - t, info, chat.session().backend_note))
    print("commands: /new /sys TEXT /temp X /think on|off /stats /quit   (Ctrl-C stops a reply)")
    while True:
        try:
            text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text == "/quit":
            return 0
        msg = command(text)
        if msg is not None:
            print("[%s]" % msg)
            continue
        sys.stdout.write("Assistant: ")
        try:
            for chunk in chat.stream_reply(text, args.max_tokens):
                sys.stdout.write(chunk)
                sys.stdout.flush()
        except KeyboardInterrupt:
            chat.stop()
        print("\n[%s]" % chat.stats())


# ---------------------------------------------------------------------------
# curses mode
# ---------------------------------------------------------------------------

def _width(ch):
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


class Screen(object):
    def __init__(self, stdscr, curses):
        self.c = curses
        self.s = stdscr
        curses.curs_set(1)
        self.s.timeout(POLL_MS)
        self.s.keypad(True)
        try:
            curses.start_color()
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_YELLOW, -1)
            curses.init_pair(3, curses.COLOR_GREEN, -1)
        except curses.error:
            pass
        self.rows, self.cols = self.s.getmaxyx()
        self.buf = ""
        self.view_off = 0
        self.lines = []   # [pair, text]

    def push(self, text, pair=0):
        self.lines.append([pair, text])
        self.view_off = 0
        return len(self.lines) - 1

    def set(self, idx, text):
        self.lines[idx][1] = text
        self.view_off = 0

    def wrap(self, text):
        """Wrap by terminal columns (CJK/emoji take 2), preferring spaces."""
        out = []
        w = max(2, self.cols - 1)
        for raw in text.split("\n"):
            line, col, last_space = "", 0, -1
            for ch in raw:
                cw = _width(ch)
                if col + cw > w and ch == " ":
                    out.append(line)
                    line, col, last_space = "", 0, -1
                    continue
                if col + cw > w:
                    if last_space > 0 and last_space > len(line) // 2:
                        out.append(line[:last_space])
                        line = line[last_space + 1:]
                    else:
                        out.append(line)
                        line = ""
                    col = sum(_width(c) for c in line)
                    last_space = line.rfind(" ")
                line += ch
                col += cw
                if ch == " ":
                    last_space = len(line) - 1
            out.append(line)
        return out

    def draw(self, status, sub):
        c = self.c
        self.rows, self.cols = self.s.getmaxyx()
        self.s.erase()
        try:
            self.s.addnstr(0, 0, status[: self.cols - 1].ljust(self.cols - 1), self.cols - 1,
                           c.color_pair(2) | c.A_REVERSE)
            self.s.addnstr(1, 0, sub[: self.cols - 1], self.cols - 1, c.A_DIM)
            flat = []
            for pair, text in self.lines:
                for l in self.wrap(text):
                    flat.append((pair, l))
            avail = max(1, self.rows - 4)
            self.view_off = min(self.view_off, max(0, len(flat) - avail))
            start = max(0, len(flat) - avail - self.view_off)
            for i, (pair, l) in enumerate(flat[start:start + avail]):
                self.s.addnstr(i + 2, 0, l, self.cols - 1, c.color_pair(pair))
            prompt = "> " + self.buf
            vis = prompt[-(self.cols - 2):]
            self.s.addnstr(self.rows - 1, 0, vis, self.cols - 1)
            self.s.move(self.rows - 1, min(len(vis), self.cols - 2))
        except c.error:
            pass
        self.s.refresh()

    def key(self):
        """Returns ('text', str) on Enter, ('esc', None), or (None, None)."""
        c = self.c
        try:
            k = self.s.get_wch()
        except c.error:
            return None, None
        if k in ("\n", "\r", c.KEY_ENTER):
            text, self.buf = self.buf, ""
            return "text", text
        if k == "\x1b":
            return "esc", None
        if k in (c.KEY_BACKSPACE, "\x7f", "\b"):
            self.buf = self.buf[:-1]
        elif k == c.KEY_PPAGE:
            self.view_off += SCROLL
        elif k == c.KEY_NPAGE:
            self.view_off = max(0, self.view_off - SCROLL)
        elif isinstance(k, str) and k.isprintable():
            self.buf += k
        return None, None


def run_curses(stdscr, args):
    import curses
    os.environ.setdefault("ESCDELAY", "25")
    scr = Screen(stdscr, curses)
    q = queue.Queue()
    state = {"busy": True, "loaded": False}
    status = "loading %s ..." % os.path.basename(args.model)
    sub = "local only - no network"
    scr.push("ggufchat - fully offline. Esc stops a reply, /quit exits.", 1)

    def do_load():
        try:
            q.put(("loaded", load(args, log=lambda m: q.put(("status", m)))))
        except Exception as e:
            q.put(("error", "load failed: %s" % e))

    threading.Thread(target=do_load, daemon=True).start()
    gen_idx = -1
    gen_text = ""

    while True:
        # drain events every tick so tokens appear as they are generated
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "status":
                    sub = payload
                elif kind == "loaded":
                    state["loaded"] = True
                    state["busy"] = False
                    status = payload
                    sub = chat.session().backend_note
                    scr.push("model loaded. Say something.", 3)
                elif kind == "error":
                    state["busy"] = False
                    status = "error"
                    scr.push(payload, 2)
                elif kind == "chunk":
                    gen_text += payload
                    scr.set(gen_idx, "Assistant: " + gen_text)
                elif kind == "done":
                    state["busy"] = False
                    sub = chat.stats()
        except queue.Empty:
            pass

        if state["busy"] and state["loaded"]:
            ph = getattr(chat.session(), "phase", "")
            sub = "thinking... (Esc to stop)" if ph == "thinking" else (
                "reading prompt..." if ph == "prompt" else "generating... (Esc to stop)")
        scr.draw(status, sub)
        kind, text = scr.key()
        if kind == "esc":
            if state["busy"] and state["loaded"]:
                chat.stop()
            continue
        if kind != "text":
            continue
        cmd = text.strip()
        if cmd == "/quit":
            chat.stop()
            return
        if not cmd:
            continue
        if state["busy"] or not state["loaded"]:
            scr.buf = text            # not ready yet: keep what was typed
            continue
        msg = command(cmd)
        if msg is not None:
            if cmd == "/new" or cmd.startswith("/sys"):
                scr.lines = []
            scr.push("[%s]" % msg, 1)
            continue
        scr.push("You: " + cmd, 1)
        gen_idx = scr.push("Assistant: ")
        gen_text = ""
        state["busy"] = True

        def gen(t=cmd):
            try:
                for chunk in chat.stream_reply(t, args.max_tokens):
                    q.put(("chunk", chunk))
            except Exception as e:
                q.put(("chunk", "[error: %s]" % e))
            q.put(("done", ""))

        threading.Thread(target=gen, daemon=True).start()


def main(argv=None):
    args = parse_args(argv)
    if args.plain:
        raise SystemExit(run_plain(args))
    import curses
    curses.wrapper(run_curses, args)


if __name__ == "__main__":
    main()
