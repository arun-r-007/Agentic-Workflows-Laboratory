"""
WORKFLOW 1 - PROMPT CHAINING
A task is split into fixed steps. The output of each step is the input of the next.
A "gate" (a plain Python check) between steps stops the chain if something is wrong.

    input -> [LLM: outline] -> gate -> [LLM: draft] -> [LLM: polish] -> output
"""
import time

import ui
from llm import call_llm, model_label

STEPS = [
    ("Outline", "Write a 3-point outline for a short article about: {x}"),
    ("Draft", "Write a 150-word article that follows this outline:\n{x}"),
    ("Polish", "Polish this article for clarity and fix any grammar. "
               "Return ONLY the polished article, with no comments before or after:\n{x}"),
]


def gate_outline_ok(outline: str) -> bool:
    """Programmatic check between steps: outline must not be empty."""
    return len(outline.strip()) > 0


def prompt_chain(topic: str) -> str:
    result = topic
    for i, (name, template) in enumerate(STEPS, start=1):
        t = time.time()
        result = call_llm(template.format(x=result))
        is_last = i == len(STEPS)
        color = "green" if is_last else "cyan"
        title = f"Step {i}/{len(STEPS)} · {name}" + ("  →  FINAL RESULT" if is_last else "")
        ui.section(title, color, note=ui.secs(t))
        ui.panel(result, color)

        if i == 1:
            if not gate_outline_ok(result):
                ui.tag("gate", ui.badge("FAIL", "red") + " outline was empty, chain stopped", "red")
                raise RuntimeError("Gate failed: outline was empty, chain stopped.")
            ui.tag("gate", ui.badge("PASS", "green") + " outline looks OK, continuing", "green")
    return result

    
def main():
    start = time.time()
    ui.banner("Workflow 1 · Prompt Chaining",
              "Fixed steps; each output feeds the next, with a gate check", model_label())
    ui.flow("topic → [outline] → gate → [draft] → [polish] → result")
    topic = "why renewable energy matters"
    ui.tag("input", topic, "magenta")
    prompt_chain(topic)
    ui.done(start)


if __name__ == "__main__":
    ui.run(main)
