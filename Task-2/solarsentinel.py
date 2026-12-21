"""
SolarSentinel AI - Solar plant fault diagnosis with human-approved remote control.

    python solarsentinel.py                          # pick a scenario from a menu
    python solarsentinel.py -s string_fault          # run one scenario
    python solarsentinel.py -s grid_trip -d "a;r:Owner is away, call first"   # scripted decisions
    python solarsentinel.py -s soiling -v            # also print every tool's full JSON

The agent reads the plant's data on its own, but every action that changes the plant,
spends money or contacts a person waits for the engineer's approve / edit / reject.
"""
import argparse
import time

import ui
from agent import Agent, Audit
from approval import ApprovalGate
from brain import LLMBrain, MockBrain
from llm import PROVIDER, model_label
from plant import SCENARIOS, Plant


def pick_scenario():
    ui.section("Choose a plant problem to investigate", "cyan")
    keys = list(SCENARIOS)
    for i, k in enumerate(keys, 1):
        print(f"  {ui.c(str(i), 'cyan', bold=True)}. {ui.c(k, bold=True):<24} {SCENARIOS[k]['title']}")
    while True:
        raw = input(ui.c("  number: ", "white", bold=True)).strip()
        if raw.isdigit() and 1 <= int(raw) <= len(keys):
            return keys[int(raw) - 1]
        if raw in SCENARIOS:
            return raw
        ui.warn(f"type 1-{len(keys)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-s", "--scenario", choices=list(SCENARIOS))
    ap.add_argument("-d", "--decisions", help='scripted human decisions, e.g. "a;e:{\\"kw\\": 7};r:reason"')
    ap.add_argument("-v", "--verbose", action="store_true", help="print full tool results")
    args = ap.parse_args()

    start = time.time()
    ui.banner("SolarSentinel AI",
              "Solar fault diagnosis · every action approved by a human engineer", model_label())
    ui.flow("read data → diagnose → guardrails → HUMAN approve/edit/reject → act → verify → report")

    scenario = args.scenario or pick_scenario()
    plant = Plant(scenario)
    ui.section(f"Alert: {SCENARIOS[scenario]['title']}", "yellow", note=f"scenario: {scenario}")
    print("  " + ui.c(SCENARIOS[scenario]["story"], italic=True))
    print()

    task = ("Investigate plant SS-ROOF-017. The owner reports: "
            f"\"{SCENARIOS[scenario]['story']}\" Find the cause and fix it safely.")
    brain = MockBrain() if PROVIDER == "mock" else LLMBrain(task)
    scripted = [d.strip() for d in args.decisions.split(";")] if args.decisions else None
    audit = Audit(scenario)
    audit.log("start", scenario=scenario, provider=PROVIDER, model=model_label(), task=task)

    report = Agent(plant, brain, ApprovalGate(plant, scripted), audit, verbose=args.verbose).run()

    ui.final(report)
    path = audit.save_report(report)
    audit.log("finish", report=report)
    print()
    ui.tag("saved", ui.c(path, "gray") + ui.c("  (+ audit.jsonl with every step and decision)", "gray"), "gray")
    ui.done(start)


if __name__ == "__main__":
    ui.run(main)
