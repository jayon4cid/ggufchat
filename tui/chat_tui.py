#!/usr/bin/env python3
"""ggufchat TUI - curses chat interface for the local GGUF engine.

Runs under Termux or any terminal with Python 3.8+. Fully offline.

Keys:
  Enter        send message
  PgUp / PgDn  scroll transcript
  /new         start a new conversation
  /quit        exit
"""
import os
import queue
import sys
import threading

_CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core")
sys.path.insert(0, os.path.abspath(_CORE))

import curses  # noqa: E402

import chat  # noqa: E402

POLL_MS = 50
SCROLL = 5


class Screen:
    def __init__(self, stdscr):
        self.s = stdscr
        curses.curs_set(1)
        self.s.nodelay(True)
        self.s.timeout(POLL_MS)
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)
        curses.init_pair(2, curses.COLOR_YELLOW, -1)
        curses.init_pair(3, curses.COLOR_GREEN, -1)
        self.rows, self.cols = self.s.getmaxyx()
        self.input_win = curses.newwin(1, self.cols, self.rows - 1, 0)
        self.buf = ""
        self.view_off = 0
        self.lines = []

    def resize(self):
        self.rows, self.cols = self.s.getmaxyx()
        self.input_win.resize(1, self.cols)
        self.input_win.mvwin(self.rows - 1, 0)

    def wrap(self, text):
        out = []
        for raw in text.split("\n"):
            if not raw:
                out.append("")
                continue
            while len(raw) > self.cols:
                out.append(raw[: self.cols])
                raw = raw[self.cols :]
            out.append(raw)
        return out

    def push(self, line, pair=0):
        self.lines.append((pair, self.wrap(line)))
        self.view_off = 0

    def replace(self, idx, line, pair=0):
        self.lines[idx] = (pair, self.wrap(line))
        self.view_off = 0

    def draw(self, status):
        self.s.erase()
        bar = status[: self.cols - 1]
        self.s.attron(curses.color_pair(2) | curses.A_REVERSE)
        self.s.addnstr(0, 0, bar.ljust(self.cols - 1), self.cols - 1)
        self.s.attroff(curses.color_pair(2) | curses.A_REVERSE)
        flat = []
        for pair, ls in self.lines:
            for l in ls:
                flat.append((pair, l))
        avail = max(1, self.rows - 3)
        start = max(0, len(flat) - avail - self.view_off)
        for i, (pair, l) in enumerate(flat[start : start + avail]):
            if pair:
                self.s.attron(curses.color_pair(pair))
            self.s.addnstr(i + 2, 0, l, self.cols - 1)
            if pair:
                self.s.attroff(curses.color_pair(pair))
        self.s.noutrefresh()
        self.input_win.erase()
        self.input_win.addnstr(0, 0, "> " + self.buf, self.cols - 3)
        self.input_win.noutrefresh()
        curses.doupdate()

    def handle_key(self, key):
        if key in (curses.KEY_ENTER, 10, 13):
            text, self.buf = self.buf, ""
            return text
        if key in (curses.KEY_BACKSPACE, 127, 8):
            self.buf = self.buf[:-1]
        elif key == curses.KEY_PPAGE:
            self.view_off += SCROLL
        elif key == curses.KEY_NPAGE:
            self.view_off = max(0, self.view_off - SCROLL)
        elif key == curses.KEY_RESIZE:
            self.resize()
        elif 32 <= key < 256:
            self.buf += chr(key)
        return None


def run(stdscr, model_path):
    scr = Screen(stdscr)
    q = queue.Queue()
    worker = {"t": None}

    def load():
        try:
            q.put(("info", chat.load_model(model_path)))
        except Exception as e:
            q.put(("error", str(e)))

    worker["t"] = threading.Thread(target=load, daemon=True)
    worker["t"].start()

    loaded = False
    streaming = False
    gen_idx = -1
    gen_text = ""
    status = "loading %s ..." % os.path.basename(model_path)
    scr.push("ggufchat - local only, no network, GGUF models", 1)

    while True:
        if worker["t"] is not None and not worker["t"].is_alive():
            worker["t"] = None
            try:
                while True:
                    kind, payload = q.get_nowait()
                    if kind == "info":
                        loaded = True
                        status = payload
                        scr.push("model loaded: %s" % payload, 3)
                    elif kind == "error":
                        status = "load failed"
                        scr.push("error: %s" % payload, 2)
                        streaming = False
                    elif kind == "chunk":
                        gen_text += payload
                        scr.replace(gen_idx, "Assistant: %s" % gen_text)
                    elif kind == "done":
                        streaming = False
                        status = chat.info()
                        scr.push("", 0)
            except queue.Empty:
                pass

        scr.draw(status)
        key = stdscr.getch()
        if key == -1:
            continue
        text = scr.handle_key(key)
        if text is None:
            continue
        cmd = text.strip()
        if cmd == "/quit":
            return
        if cmd == "/new":
            chat.reset()
            scr.lines = []
            scr.push("new conversation", 1)
            continue
        if not cmd or not loaded or streaming or worker["t"] is not None:
            continue
        scr.push("You: %s" % cmd, 1)
        scr.push("Assistant: ", 0)
        gen_idx = len(scr.lines) - 1
        gen_text = ""
        streaming = True

        def gen(t=cmd):
            try:
                for chunk in chat.stream_reply(t):
                    q.put(("chunk", chunk))
            except Exception as e:
                q.put(("chunk", "[error: %s]" % e))
            q.put(("done", ""))

        worker["t"] = threading.Thread(target=gen, daemon=True)
        worker["t"].start()


def main():
    if len(sys.argv) < 2:
        print("usage: chat_tui.py MODEL.gguf [MAX_NEW_TOKENS]")
        raise SystemExit(2)
    if len(sys.argv) > 2:
        chat.stream_reply.__defaults__ = (int(sys.argv[2]),)
    curses.wrapper(run, sys.argv[1])


if __name__ == "__main__":
    main()
