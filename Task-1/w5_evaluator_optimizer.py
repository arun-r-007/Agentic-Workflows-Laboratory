"""
WORKFLOW 5 - EVALUATOR-OPTIMIZER
One LLM generates, a second LLM evaluates against criteria and gives feedback.
Loop until the evaluator says PASS or we hit a max number of rounds.

    task -> [Generator] -> [Evaluator] --FAIL + feedback--> [Generator] ...
                                    \\--PASS--> output
"""
import time

import ui
from llm import call_llm, model_label

CRITERIA = "accurate, under 100 words, and includes one concrete example"


def generate(task: str, previous: str = "", feedback: str = "") -> str:
    if not previous:
        return call_llm(task)
    return call_llm(
        f"Improve your answer.\nTask: {task}\nPrevious answer: {previous}\n"
        f"Feedback to fix: {feedback}\nReturn only the revised answer."
    )


def evaluate(task: str, answer: str) -> tuple[bool, str]:
    verdict = call_llm(
        f"Evaluate this answer. Criteria: it must be {CRITERIA}.\n"
        f"Task: {task}\nAnswer: {answer}\n"
        "Reply 'PASS: <reason>' or 'FAIL: <what to fix>'."
    ).strip()
    return verdict.lstrip("*` ").upper().startswith("PASS"), verdict


def evaluator_optimizer(task: str, max_rounds: int = 4) -> str:
    answer, feedback = "", ""
    for round_no in range(1, max_rounds + 1):
        t = time.time()
        answer = generate(task, answer, feedback)
        passed, feedback = evaluate(task, answer)

        color = "green" if passed else "yellow"
        words = len(answer.split())
        ui.section(f"Round {round_no}/{max_rounds} · Generator", color, note=f"{words} words · {ui.secs(t)}")
        ui.panel(answer, color)
        ui.tag("evaluator", ui.badge("PASS" if passed else "FAIL", "green" if passed else "red")
               + " " + feedback.split(":", 1)[-1].strip(), "green" if passed else "red")
        if passed:
            break
    else:
        ui.warn(f"stopped after {max_rounds} rounds without a PASS")
    return answer


def main():
    start = time.time()
    ui.banner("Workflow 5 · Evaluator-Optimizer",
              "Generate → evaluate → revise loop until PASS", model_label())
    ui.flow("task → [generate] → [evaluate] → FAIL? revise with feedback → ... → PASS")
    task = "Explain what an API is."
    ui.tag("input", task, "magenta")
    ui.tag("criteria", CRITERIA, "magenta")
    ui.final(evaluator_optimizer(task))
    ui.done(start)


if __name__ == "__main__":
    ui.run(main)
