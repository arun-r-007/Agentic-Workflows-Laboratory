"""
ui.py - Neat, coloured terminal output for the workflows.

Standard library only: it uses ANSI colour codes, which work in Windows Terminal,
PowerShell, cmd, VS Code and Mac/Linux terminals. It also renders the simple
Markdown that models like to reply with (headings, **bold**, *italic*, `code`,
bullet/numbered lists, tables, ---), so replies look clean instead of raw.

Set NO_COLOR=1 to turn colours off (FORCE_COLOR=1 forces them on).
"""
import os
import re
import shutil
import sys
import time

if os.name == "nt":
    os.system("")  # switches on ANSI colour support in the classic Windows console
try:
    sys.stdout.reconfigure(encoding="utf-8")  # emojis / box lines must not crash on Windows
except (AttributeError, ValueError):
    pass

COLOR = bool(os.getenv("FORCE_COLOR")) or (sys.stdout.isatty() and not os.getenv("NO_COLOR"))
WIDTH = max(60, min(shutil.get_terminal_size((100, 24)).columns, 110))

_FG = {"red": 31, "green": 32, "yellow": 33, "blue": 34, "magenta": 35,
       "cyan": 36, "white": 37, "gray": 90}
_ANSI = re.compile(r"\033\[[0-9;]*m")


# ---------- low-level helpers ----------
def c(text, color=None, bold=False, dim=False, italic=False, inverse=False):
    """Wrap text in ANSI style codes (does nothing when colours are off)."""
    if not COLOR:
        return text
    codes = [code for flag, code in ((bold, "1"), (dim, "2"), (italic, "3"), (inverse, "7")) if flag]
    if color:
        codes.append(str(_FG[color]))
    return f"\033[{';'.join(codes)}m{text}\033[0m" if codes else text


def _vis(s):
    """Visible length of a string (ignores colour codes)."""
    return len(_ANSI.sub("", s))


def _inline(s):
    """**bold**, *italic*, `code` -> terminal styles."""
    if not COLOR:
        return s
    s = re.sub(r"`([^`]+)`", "\033[33m\\1\033[39m", s)
    s = re.sub(r"\*\*(.+?)\*\*", "\033[1m\\1\033[22m", s)
    s = re.sub(r"(?<![\w*])\*(?![\s*])(.+?)(?<![\s*])\*(?![\w*])", "\033[3m\\1\033[23m", s)
    return s


def _wrap(s, width):
    """Word-wrap using the visible length, so colour codes don't break alignment."""
    lines, cur, n = [], "", 0
    for word in s.split():
        wl = _vis(word)
        if cur and n + 1 + wl > width:
            lines.append(cur)
            cur, n = word, wl
        else:
            cur, n = (f"{cur} {word}", n + 1 + wl) if cur else (word, wl)
    lines.append(cur)
    return lines


# ---------- building blocks used by the workflows ----------
def banner(title, subtitle="", model=""):
    """Big box at the top of each workflow."""
    w = WIDTH - 2
    print()
    print(c("╭" + "─" * w + "╮", "magenta"))
    rows = [(title.upper(), dict(color="white", bold=True)),
            (subtitle, dict(color="gray")),
            (f"model: {model}" if model else "", dict(color="cyan"))]
    for txt, style in rows:
        if txt:
            txt = txt[: w - 4]
            print(c("│", "magenta") + "  " + c(txt, **style) + " " * (w - 2 - len(txt)) + c("│", "magenta"))
    print(c("╰" + "─" * w + "╯", "magenta"))


def flow(diagram):
    """One-line picture of how the workflow moves."""
    print(c("  flow  ", "gray", bold=True) + c(diagram, "gray", italic=True))


def shorten(text, width):
    """Cut text to fit `width` characters, adding … if it was too long."""
    return text if len(text) <= width else text[: max(width - 1, 0)] + "…"


def section(title, color="cyan", note=""):
    """A coloured header for one step."""
    title = shorten(title, WIDTH - 4 - (len(note) + 2 if note else 0))
    print()
    head = c("▌ ", color) + c(title, color, bold=True)
    if note:
        head += "  " + c(note, "gray")
    print(head)


def panel(text, color="cyan"):
    """Print a model reply with a coloured bar on the left and Markdown rendered."""
    bar = f"\033[{_FG[color]}m│\033[39m " if COLOR else "│ "
    inner = WIDTH - 2
    in_code = False
    for raw in (text or "(empty reply)").strip("\n").splitlines():
        line = raw.rstrip()
        stripped = line.strip()

        if stripped.startswith("```"):                      # code block fence
            in_code = not in_code
            continue
        if in_code:
            print(bar + c(line, "yellow"))
            continue
        if not stripped:                                     # blank line
            print(bar)
            continue
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):  # --- horizontal rule
            print(bar + c("─" * (inner - 4), "gray"))
            continue
        m = re.match(r"(#{1,6})\s+(.*)", stripped)           # # heading
        if m:
            print(bar + c(re.sub(r"[*`]", "", m.group(2)), color, bold=True))
            continue
        if stripped.startswith("|"):                         # | table | row |
            if re.fullmatch(r"[|\s:-]+", stripped):
                print(bar + c(stripped, "gray"))
            else:
                print(bar + _inline(stripped).replace("|", c("|", "gray")))
            continue
        if stripped.startswith(">"):                         # > quote
            for part in _wrap(_inline(stripped.lstrip("> ")), inner - 2):
                print(bar + c("┃ ", "gray") + c(part, italic=True))
            continue

        indent = min(len(line) - len(line.lstrip()), 8)
        bullet = re.match(r"([-*•+])\s+(.*)", stripped)
        number = re.match(r"(\d+[.)])\s+(.*)", stripped)
        if bullet:
            marker, body, mlen = c("•", color, bold=True), bullet.group(2), 1
        elif number:
            marker, body, mlen = c(number.group(1), color, bold=True), number.group(2), len(number.group(1))
        else:
            marker, body, mlen = "", stripped, 0
        first = " " * indent + (marker + " " if marker else "")
        hang = " " * indent + (" " * (mlen + 1) if marker else "")
        for k, part in enumerate(_wrap(_inline(body), inner - len(hang))):
            print(bar + (first if k == 0 else hang) + part)


def tag(name, msg, color="cyan"):
    """[name] message  - for short status lines."""
    print(c(f"[{name}]", color, bold=True) + " " + msg)


def badge(text, color):
    """A small coloured label, e.g. PASS / FAIL / SAFE."""
    return c(f" {text} ", color, bold=True, inverse=True)


def final(text):
    section("FINAL RESULT", "green")
    panel(text, "green")


def warn(msg):
    print(c("⚠ " + msg, "yellow"))


def error(msg):
    """Red box for a problem, instead of a long Python traceback."""
    print()
    print(c("✖ Could not finish", "red", bold=True))
    bar = f"\033[{_FG['red']}m│\033[39m " if COLOR else "│ "
    for line in str(msg).strip().splitlines():
        for part in _wrap(line, WIDTH - 2) if line.strip() else [""]:
            print(bar + part)
    print()


def run(main):
    """Run a workflow's main(); show model/API problems neatly instead of crashing."""
    from llm import LLMError
    try:
        main()
    except LLMError as e:
        error(e)
    except KeyboardInterrupt:
        print()
        warn("stopped by you (Ctrl+C)")


def secs(start):
    return f"{time.time() - start:.1f}s"


def done(start):
    print()
    print(c(f"✔ Done in {secs(start)}", "green", bold=True))
    print()
