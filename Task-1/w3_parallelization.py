"""
WORKFLOW 3 - PARALLELIZATION
Several LLM calls run at the same time, then a program combines the results.
Two flavours:

  Sectioning: split a task into independent parts, run them in parallel, join them.
  Voting:     run the SAME task several times, take the majority answer.
"""
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import ui
from llm import call_llm, model_label

ASPECT_COLORS = {"pros": "green", "cons": "red", "target customers": "blue"}


def run_parallel(prompts: list[str]) -> list[str]:
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(pool.map(call_llm, prompts))


def sectioning(product: str) -> list[tuple[str, str]]:
    """Return [(aspect, text), ...] - all aspects written at the same time."""
    aspects = list(ASPECT_COLORS)
    prompts = [f"In 2 sentences, describe the {a} of: {product}" for a in aspects]
    return list(zip(aspects, run_parallel(prompts)))


def voting(content: str, n: int = 3) -> tuple[str, list[str]]:
    """Return (winner, votes)."""
    prompt = f"Vote: is this safe to publish? Reply SAFE or UNSAFE only.\n\n{content}"
    votes = [v.strip().strip(".*` ").upper() for v in run_parallel([prompt] * n)]
    winner, _ = Counter(votes).most_common(1)[0]
    return winner, votes


def _vote_color(v):
    return "green" if v == "SAFE" else "red" if v == "UNSAFE" else "yellow"


def main():
    start = time.time()
    ui.banner("Workflow 3 · Parallelization",
              "Run calls at once: sectioning + voting", model_label())

    # --- Sectioning ---
    product = "a solar-powered phone charger"
    ui.section("Part A · Sectioning", "cyan", note="3 calls in parallel")
    ui.flow("product → [pros] [cons] [customers] (same time) → joined report")
    ui.tag("input", product, "magenta")
    t = time.time()
    parts = sectioning(product)
    for aspect, text in parts:
        color = ASPECT_COLORS[aspect]
        ui.section(aspect.title(), color)
        ui.panel(text, color)
    ui.tag("time", f"all {len(parts)} parts finished in {ui.secs(t)}", "gray")

    # --- Voting ---
    content = "Our new recipe for chocolate cake uses less sugar."
    ui.section("Part B · Voting", "cyan", note="same question asked 3 times")
    ui.flow("content → [vote] [vote] [vote] (same time) → majority wins")
    ui.tag("input", content, "magenta")
    t = time.time()
    winner, votes = voting(content)
    ui.tag("votes", "  ".join(ui.badge(v, _vote_color(v)) for v in votes), "cyan")
    ui.tag("result", ui.badge(winner, _vote_color(winner))
           + f"  ({votes.count(winner)}/{len(votes)} votes, {ui.secs(t)})", _vote_color(winner))
    ui.done(start)


if __name__ == "__main__":
    ui.run(main)
