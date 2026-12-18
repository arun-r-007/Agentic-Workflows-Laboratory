"""
WORKFLOW 4 - ORCHESTRATOR-WORKERS
Unlike parallelization, the subtasks are NOT fixed in code. An orchestrator LLM
decides them at run time, hands each to a worker LLM, then a final call
synthesises the workers' results.

    task -> [Orchestrator: plan subtasks as JSON] -> worker, worker, worker -> [Synthesiser] -> output
"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import ui
from llm import call_llm, model_label

WORKER_ROLES = {
    "researcher": "You gather accurate facts and present them as bullet points.",
    "writer": "You write clear, engaging prose.",
    "critic": "You point out weaknesses, risks and limitations honestly.",
}
WORKER_COLORS = {"researcher": "blue", "writer": "magenta", "critic": "yellow"}


def plan(task: str) -> list[dict]:
    reply = call_llm(
        f"Break this task into 2-4 subtasks.\nTask: {task}\n"
        f"Available workers: {list(WORKER_ROLES)}.\n"
        'Reply ONLY with JSON like [{"worker": "researcher", "task": "..."}]'
    )
    match = re.search(r"\[.*\]", reply, re.DOTALL)     # tolerate extra text around the JSON
    return json.loads(match.group(0)) if match else []


def run_worker(sub: dict) -> str:
    role = WORKER_ROLES.get(sub["worker"], "You are a helpful assistant.")
    return call_llm(sub["task"], system=role)


def orchestrate(task: str) -> str:
    # 1. orchestrator plans
    t = time.time()
    subtasks = plan(task)
    ui.section("Step 1 · Orchestrator plan", "cyan", note=f"{len(subtasks)} subtasks · {ui.secs(t)}")
    for i, s in enumerate(subtasks, start=1):
        color = WORKER_COLORS.get(s["worker"], "white")
        task_text = ui.shorten(s["task"], ui.WIDTH - len(s["worker"]) - 10)
        print(f"  {ui.c(str(i) + '.', 'gray')} {ui.badge(s['worker'].upper(), color)}  {task_text}")

    # 2. workers run in parallel
    t = time.time()
    with ThreadPoolExecutor() as pool:
        results = list(pool.map(run_worker, subtasks))
    ui.section("Step 2 · Workers", "cyan", note=f"ran in parallel · {ui.secs(t)}")
    for s, r in zip(subtasks, results):
        color = WORKER_COLORS.get(s["worker"], "white")
        ui.section(f"{s['worker'].title()} — {s['task']}", color)
        ui.panel(r, color)

    # 3. synthesiser combines
    t = time.time()
    combined = "\n\n".join(f"[{s['worker']}] {s['task']}\n{r}" for s, r in zip(subtasks, results))
    answer = call_llm(f"Combine these worker results into one coherent answer for: {task}\n\n{combined}")
    ui.tag("synthesiser", f"combined {len(results)} results in {ui.secs(t)}", "green")
    return answer


def main():
    start = time.time()
    ui.banner("Workflow 4 · Orchestrator-Workers",
              "LLM plans subtasks at run time, workers do them, results merged", model_label())
    ui.flow("task → [orchestrator plans] → workers (parallel) → [synthesiser] → result")
    task = "Write a short briefing on electric cars"
    ui.tag("input", task, "magenta")
    ui.final(orchestrate(task))
    ui.done(start)


if __name__ == "__main__":
    ui.run(main)
