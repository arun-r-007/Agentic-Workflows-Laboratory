"""
tools/screenshot.py - Run a workflow and save its coloured terminal output as an SVG image.

Standard library only. Used to make the pictures in README.md:

    python tools/screenshot.py w1_prompt_chaining      -> docs/images/w1_prompt_chaining.svg
    python tools/screenshot.py all                     -> all five workflows

Each run also saves the output to docs/output/<name>.txt (plain) and .ansi (raw).
    python tools/screenshot.py all --render-only    -> redraw pictures, no API calls
Note: running all five with a real model uses about 25 API requests.
"""
import html
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOWS = ["w1_prompt_chaining", "w2_routing", "w3_parallelization",
             "w4_orchestrator_workers", "w5_evaluator_optimizer"]
COLS = 100          # terminal width used for the picture
FONT, CW, LH = 14, 8.4, 19   # font size, char width, line height (px)

PALETTE = {"bg": "#1e1e2e", "fg": "#d4d4d4", "bar": "#2b2b3c",
           30: "#3a3a3a", 31: "#f14c4c", 32: "#23d18b", 33: "#e5c07b", 34: "#3b8eea",
           35: "#d670d6", 36: "#29b8db", 37: "#e5e5e5", 90: "#8a8a8a"}
ANSI = re.compile(r"\033\[([0-9;]*)m")


def run(name):
    env = {**os.environ, "FORCE_COLOR": "1", "COLUMNS": str(COLS), "PYTHONIOENCODING": "utf-8"}
    out = subprocess.run([sys.executable, f"{name}.py"], cwd=ROOT, env=env,
                         capture_output=True, text=True, encoding="utf-8").stdout
    return out.strip("\n").splitlines()


def parse(line):
    """Split one ANSI line into (col, text, style) spans."""
    spans, col, pos = [], 0, 0
    st = {"fg": None, "bold": False, "dim": False, "italic": False, "inv": False}
    for m in ANSI.finditer(line + "\033[m"):
        text = line[pos:m.start()]
        if text:
            spans.append((col, text, dict(st)))
            col += len(text)
        pos = m.end()
        for code in (int(x) if x else 0 for x in m.group(1).split(";")):
            if code == 0:
                st.update(fg=None, bold=False, dim=False, italic=False, inv=False)
            elif code == 1: st["bold"] = True
            elif code == 2: st["dim"] = True
            elif code == 3: st["italic"] = True
            elif code == 7: st["inv"] = True
            elif code == 22: st["bold"] = st["dim"] = False
            elif code == 23: st["italic"] = False
            elif code == 27: st["inv"] = False
            elif code == 39: st["fg"] = None
            elif code in PALETTE: st["fg"] = code
    return spans


def trim(lines, keep=12):
    """Shorten each long model reply (the lines with the │ bar) but keep every header,
    so the picture shows the whole flow. Full text is in docs/output/<name>.txt."""
    out, run_ = [], []

    def flush():
        if len(run_) > keep + 2:
            bar = run_[0][: run_[0].index("│") + 1] + "\033[39m " if "│" in run_[0] else ""
            out.extend(run_[:keep])
            out.append(f"{bar}\033[90m⋮  ({len(run_) - keep} more lines - see docs/output)\033[0m")
        else:
            out.extend(run_)
        run_.clear()

    for line in lines:
        if ANSI.sub("", line).startswith("│"):
            run_.append(line)
        else:
            flush()
            out.append(line)
    flush()
    return out


def to_svg(lines, title):
    pad, top = 16, 40
    width = int(COLS * CW + 2 * pad)
    height = int(top + len(lines) * LH + pad)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="Consolas, \'Cascadia Mono\', Menlo, monospace" '
           f'font-size="{FONT}">',
           f'<rect width="100%" height="100%" rx="10" fill="{PALETTE["bg"]}"/>',
           f'<rect width="100%" height="30" rx="10" fill="{PALETTE["bar"]}"/>',
           f'<rect y="20" width="100%" height="10" fill="{PALETTE["bar"]}"/>',
           '<circle cx="18" cy="15" r="6" fill="#ff5f57"/><circle cx="38" cy="15" r="6" fill="#febc2e"/>'
           '<circle cx="58" cy="15" r="6" fill="#28c840"/>',
           f'<text x="{width / 2}" y="20" fill="#9a9a9a" text-anchor="middle" font-size="13">'
           f'{html.escape(title)}</text>']
    for i, line in enumerate(lines):
        y = top + i * LH + FONT
        for col, text, st in parse(line):
            x = pad + col * CW
            fg = PALETTE.get(st["fg"], PALETTE["fg"])
            if st["inv"]:
                out.append(f'<rect x="{x:.1f}" y="{y - FONT + 1}" width="{len(text) * CW:.1f}" '
                           f'height="{LH - 2}" rx="3" fill="{fg}"/>')
                fg = PALETTE["bg"]
            attrs = f'fill="{fg}"'
            if st["bold"]: attrs += ' font-weight="bold"'
            if st["italic"]: attrs += ' font-style="italic"'
            if st["dim"]: attrs += ' opacity="0.6"'
            if text.strip():  # force exact width so columns line up whatever font is used
                attrs += f' textLength="{len(text) * CW:.1f}" lengthAdjust="spacingAndGlyphs"'
            out.append(f'<text x="{x:.1f}" y="{y}" {attrs} xml:space="preserve">{html.escape(text)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def shoot(name, render_only=False):
    """Run the workflow (or, with render_only, reuse its last saved raw output) and save the picture."""
    cache = os.path.join(ROOT, "docs", "output", f"{name}.ansi")
    os.makedirs(os.path.join(ROOT, "docs", "images"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "docs", "output"), exist_ok=True)
    if render_only:
        with open(cache, encoding="utf-8") as f:
            lines = f.read().splitlines()
    else:
        print(f"running {name} ...", flush=True)
        lines = run(name)
        if any("Could not finish" in l or "Traceback" in l for l in lines):
            print("  FAILED - kept the previous picture. Output was:")
            print("\n".join("    " + ANSI.sub("", l) for l in lines[-5:]))
            return
        with open(cache, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    with open(os.path.join(ROOT, "docs", "output", f"{name}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(ANSI.sub("", l) for l in lines) + "\n")
    with open(os.path.join(ROOT, "docs", "images", f"{name}.svg"), "w", encoding="utf-8") as f:
        f.write(to_svg(trim(lines), f"python {name}.py"))
    print(f"  saved docs/images/{name}.svg ({len(lines)} lines)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    render_only = "--render-only" in sys.argv   # redraw pictures from saved output, no API calls
    targets = WORKFLOWS if args in ([], ["all"]) else args
    for t in targets:
        shoot(t.removesuffix(".py"), render_only)
