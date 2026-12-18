"""
WORKFLOW 2 - ROUTING
An LLM first classifies the input, then the input is sent to a specialised handler
(its own prompt) for that category.

                 +-> billing handler
    input -> [LLM: classify] -> technical handler
                 +-> general handler
"""
import time

import ui
from llm import call_llm, model_label

ROUTES = {
    "billing": "You are a billing specialist. Be precise about charges and refunds.",
    "technical": "You are a technical support engineer. Give numbered troubleshooting steps.",
    "general": "You are a friendly customer service agent.",
}
ROUTE_COLORS = {"billing": "yellow", "technical": "magenta", "general": "blue"}


def classify(query: str) -> str:
    label = call_llm(
        "Classify this customer message into exactly one word: "
        f"billing, technical, or general.\n\nMessage: {query}\nAnswer with the word only."
    ).strip().lower().strip(".*` ")
    return label if label in ROUTES else "general"   # safe fallback


def route(query: str) -> tuple[str, str]:
    """Return (category, answer)."""
    category = classify(query)
    return category, call_llm(query, system=ROUTES[category])


def main():
    start = time.time()
    ui.banner("Workflow 2 · Routing",
              "Classify the input, then send it to a specialised prompt", model_label())
    ui.flow("message → [classify] → billing | technical | general specialist")

    messages = [
        "I was charged twice for my subscription, I want a refund.",
        "The app shows an error and crashes when I login.",
        "What are your opening hours?",
    ]
    for n, q in enumerate(messages, start=1):
        t = time.time()
        category, answer = route(q)
        color = ROUTE_COLORS[category]
        ui.section(f"Message {n}/{len(messages)}", color, note=ui.secs(t))
        ui.tag("customer", ui.c(f'"{q}"', italic=True), "white")
        ui.tag("router", "→ " + ui.badge(category.upper(), color) + " specialist", color)
        ui.panel(answer, color)
    ui.done(start)


if __name__ == "__main__":
    ui.run(main)
