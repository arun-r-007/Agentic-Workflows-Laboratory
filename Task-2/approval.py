"""
approval.py - The human-in-the-loop gate.

Every action the agent proposes stops here. The engineer sees WHAT will change
(now -> after), WHY the agent wants it, the expected impact, the risk level and the
guardrail checks, then chooses:

  [a] approve   run it as proposed
  [e] edit      change the arguments first (they are checked again)
  [r] reject    don't run it; the reason goes back to the agent so it can re-plan

High-risk actions need a second confirmation (typing APPROVE).
Decisions can also be scripted (--decisions "a;r:reason;e:{json}") for demos and tests.
"""
import json
import os

import ui
from tools import TOOLS, guardrails

RISK_COLOR = {"low": "blue", "medium": "yellow", "high": "red"}


class Decision:
    def __init__(self, verdict, args=None, reason=""):
        self.verdict = verdict      # "approved", "edited", "rejected"
        self.args = args
        self.reason = reason


class ApprovalGate:
    def __init__(self, plant, scripted: list[str] | None = None, operator: str | None = None):
        self.plant = plant
        self.scripted = list(scripted) if scripted is not None else None
        self.operator = operator or os.getenv("OPERATOR_NAME", "O&M engineer")

    # ---------- showing the request ----------
    def show(self, name, args, reason, impact):
        tool = TOOLS[name]
        color = RISK_COLOR[tool.risk]
        w = ui.WIDTH - 2
        print()
        head = f"─ APPROVAL NEEDED ─ {name} "
        print(ui.c("╭" + head + "─" * (w - len(head)) + "╮", color, bold=True))
        print("  " + ui.c("risk ", "gray") + ui.badge(tool.risk.upper(), color)
              + ui.c(f"   {tool.desc}", "gray"))
        self._row("why", reason or "(agent gave no reason)")
        self._row("impact", impact or "(not stated)")
        print("  " + ui.c("change", "white", bold=True))
        for what, now, after in tool.preview(self.plant, args):
            if now == "":
                print("     " + ui.c("·", color) + " " + after)
                continue
            print("     " + ui.c(f"{what:<17}", "gray") + ui.c(str(now), "red")
                  + ui.c("  →  ", "gray") + ui.c(str(after), "green", bold=True))
        print("  " + ui.c("checks", "white", bold=True) + "  "
              + ui.c("✔ allowed tool  ✔ arguments within safe limits  ✔ logged for audit", "green"))
        print(ui.c("╰" + "─" * w + "╯", color))

    def _row(self, label, text):
        lines = ui._wrap(text, ui.WIDTH - 12)
        for i, line in enumerate(lines):
            print("  " + (ui.c(f"{label:<7}", "white", bold=True) if i == 0 else " " * 7) + " " + line)

    # ---------- asking ----------
    def _ask(self, prompt):
        if self.scripted is not None:
            answer = self.scripted.pop(0) if self.scripted else "r:no scripted decision left"
            print(ui.c(prompt, "white", bold=True) + ui.c(answer, "cyan") + ui.c("   (scripted)", "gray"))
            return answer
        return input(ui.c(prompt, "white", bold=True)).strip()

    def review(self, name, args, reason, impact) -> Decision:
        self.show(name, args, reason, impact)
        while True:
            raw = self._ask(f"  {self.operator}, [a]pprove / [e]dit / [r]eject ? ")
            choice, _, rest = raw.partition(":")
            choice = choice.strip().lower()[:1]
            if choice == "a":
                if TOOLS[name].risk == "high" and self.scripted is None:
                    if input(ui.c("  High-risk change. Type APPROVE to confirm: ", "red")).strip() != "APPROVE":
                        ui.warn("not confirmed, asking again")
                        continue
                return Decision("approved", args)
            if choice == "r":
                reason_txt = rest.strip() or (self._ask("  reason (sent back to the agent): ")
                                              if self.scripted is None else "")
                return Decision("rejected", None, reason_txt or "no reason given")
            if choice == "e":
                new_args = self._edit(name, args, rest.strip())
                if new_args is None:
                    continue
                problems = guardrails(name, new_args, self.plant)
                if problems:
                    ui.warn("edited values break a safety rule: " + "; ".join(problems))
                    if self.scripted is not None:
                        return Decision("rejected", None, "operator edit was unsafe: " + "; ".join(problems))
                    continue
                self.show(name, new_args, reason, impact)
                return Decision("edited", new_args)
            ui.warn("type a, e or r")

    def _edit(self, name, args, scripted_json):
        if scripted_json:
            try:
                return {**args, **json.loads(scripted_json)}
            except json.JSONDecodeError as e:
                ui.warn(f"scripted edit is not valid JSON: {e}")
                return args
        new = dict(args)
        print(ui.c("  Press Enter to keep a value. Lists/objects are typed as JSON.", "gray"))
        for key, value in args.items():
            shown = json.dumps(value) if not isinstance(value, str) else value
            typed = input(f"  {key} [{ui.shorten(shown, 70)}]: ").strip()
            if not typed:
                continue
            try:
                new[key] = json.loads(typed)
            except json.JSONDecodeError:
                new[key] = typed
        return new
