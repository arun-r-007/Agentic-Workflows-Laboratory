"""
agent.py - The agent loop: think -> act -> observe, with a human gate on every action.

    ┌─────────── brain picks next step ◄──────────────┐
    │                                                  │
    ▼                                                  │
  read tool? ── yes ──► run it ──────────────► result ─┤
    │ no (action)                                      │
    ▼                                                  │
  guardrails ── unsafe ──► blocked, tell brain ───────►┤
    │ safe                                             │
    ▼                                                  │
  HUMAN: approve / edit / reject ──► run or skip ─────►┘

  ...until the brain writes its final report (or the step limit is hit).
Every step is written to an audit log (runs/<time>-<scenario>/audit.jsonl).
"""
import json
import os
import time

import ui
from approval import ApprovalGate
from tools import TOOLS, guardrails

HERE = os.path.dirname(os.path.abspath(__file__))


class Audit:
    def __init__(self, scenario, root=None):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.dir = os.path.join(root or os.path.join(HERE, "runs"), f"{stamp}-{scenario}")
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "audit.jsonl")

    def log(self, event, **data):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **data}) + "\n")

    def save_report(self, text):
        path = os.path.join(self.dir, "report.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path


def summarize(tool, r):
    """One readable line for a read tool's result (the full JSON goes to the audit log)."""
    if tool == "get_plant_overview":
        return f"{r['plant']}, {r['pv']}, {r['battery']}. Owner: \"{r['owner_report']}\""
    if tool == "get_live_telemetry":
        s = "  ".join(f"{n} {v['power_kw']} kW ({v['voltage_v']} V, {v['current_a']} A)"
                      for n, v in r["strings"].items())
        return (f"{s} | PV {r['pv_power_kw']} kW vs expected {r['expected_pv_kw_if_clean_and_healthy']} kW"
                f" | grid {r['grid']['voltage_v']} V, export {r['grid']['export_kw']} kW")
    if tool == "get_weather":
        return (f"{r['irradiance_w_m2']} W/m², {r['ambient_temp_c']} °C, cloud {r['cloud_cover_pct']} %, "
                f"{r['days_since_last_rain']} days since rain, forecast {r['rain_forecast_mm_next_2_days']} mm")
    if tool == "get_alarms":
        a = r["alarms"]
        if not a:
            return "no alarms"
        return f"{len(a)} alarms: {a[0]['code']} {a[0]['text']} ({a[0]['time']} … {a[-1]['time']})"
    if tool == "get_generation_history":
        pct = [round(100 * d["actual_kwh"] / d["expected_kwh"]) for d in r["days"]]
        return "actual/expected % per day: " + " ".join(map(str, pct)) + (f"  ({r['note']})" if r.get("note") else "")
    if tool == "get_config":
        tou = "; ".join(f"{t['start']}-{t['end']} {t['action']}" for t in r["tou_schedule"])
        return f"mode {r['work_mode']}, export limit {r['export_limit_kw']} kW, battery: {tou}"
    if tool == "get_tariff":
        return ", ".join(f"{s['name']} {s['start']}-{s['end']} ₹{s['rate_per_kwh']}" for s in r["slots"])
    return ui.shorten(json.dumps(r), 160)


EVIDENCE_FIRST = ("get_live_telemetry", "get_config")   # must be read before any action
FINISH_WORDS = {"finish", "final", "done", "none", "null", "report", "final_report", ""}
META_KEYS = ("reason", "expected_impact", "risk", "thought")


def normalize(step: dict) -> dict:
    """Forgive common model slips without loosening any safety rule:
    'final' put inside args, a made-up 'finish' tool, reason/impact put inside args."""
    step = dict(step)
    args = step.get("args") if isinstance(step.get("args"), dict) else {}
    tool = step.get("tool")
    if isinstance(tool, str) and tool.strip().lower() in FINISH_WORDS:
        report = args.get("final") or args.get("report") or step.get("final")
        if report:
            return {"thought": step.get("thought", ""), "final": report}
        step["tool"] = tool = None
    if "final" in args and "final" not in step:
        return {"thought": step.get("thought", ""), "final": args["final"]}
    for k in META_KEYS:
        if k in args:
            step.setdefault(k, args.pop(k))
    step["args"] = args
    return step


class Agent:
    def __init__(self, plant, brain, gate: ApprovalGate, audit: Audit, max_steps=25, verbose=False):
        self.plant, self.brain, self.gate, self.audit = plant, brain, gate, audit
        self.max_steps, self.verbose = max_steps, verbose
        self.obs = {}        # latest result of each read tool
        self.actions = []    # every proposed action and what the human decided

    def run(self) -> str:
        for n in range(1, self.max_steps + 1):
            t0 = time.time()
            self.steps_left = self.max_steps - n
            step = normalize(self.brain.next(self))
            self.audit.log("step", n=n, step=step)
            if step.get("thought"):
                ui.tag("think", ui.c(step["thought"], italic=True), "magenta")
            if "final" in step:
                final = step["final"]
                return final if isinstance(final, str) else json.dumps(final, indent=2)
            name, args = step.get("tool"), step.get("args")
            if name is None:
                continue
            result = self._do(name, args, step)
            self.brain.observe(name, args, result)
            self.audit.log("result", tool=name, args=args, result=result, secs=round(time.time() - t0, 2))
        ui.warn(f"stopped after {self.max_steps} steps")
        return "## Stopped\nThe agent hit its step limit before finishing. See the audit log."

    def _do(self, name, args, step):
        tool = TOOLS.get(name)
        if tool is not None and tool.kind == "read":
            result = tool.run(self.plant, args)
            self.obs[name] = result
            ui.tag("read ", ui.c(name, "cyan", bold=True) + ui.c(" → ", "gray") + summarize(name, result), "cyan")
            if self.verbose:
                ui.panel("```\n" + json.dumps(result, indent=2, ensure_ascii=False) + "\n```", "gray")
            return result

        # --- an action (or an unknown tool): safety first ---
        problems = guardrails(name, args, self.plant)
        unread = [r for r in EVIDENCE_FIRST if r not in self.obs]
        if tool is not None and unread:
            problems.append("no blind changes: read " + ", ".join(unread) + " before proposing any action")
        same = [a for a in self.actions if a["tool"] == name and a["args"] == args and a["verdict"] == "rejected"]
        if same:
            problems.append("the engineer already rejected this exact action; choose a different approach")
        if problems:
            ui.tag("guard", ui.badge("BLOCKED", "red") + " " + name + ": " + "; ".join(problems), "red")
            self.actions.append({"tool": name, "args": args, "verdict": "blocked", "note": "; ".join(problems)})
            self.audit.log("blocked", tool=name, args=args, problems=problems)
            return {"executed": False, "blocked_by_safety_rules": problems}

        decision = self.gate.review(name, args, step.get("reason", ""), step.get("expected_impact", ""))
        self.audit.log("human_decision", tool=name, proposed=args, verdict=decision.verdict,
                       final_args=decision.args, reason=decision.reason, operator=self.gate.operator)
        record = {"tool": name, "args": args, "verdict": decision.verdict, "note": decision.reason}
        self.actions.append(record)
        if decision.verdict == "rejected":
            ui.tag("human", ui.badge("REJECTED", "red") + " " + decision.reason, "red")
            return {"executed": False, "rejected_by_human": True, "reason": decision.reason}

        result = tool.run(self.plant, decision.args)
        if decision.verdict == "edited":
            record["note"] = "changed to " + json.dumps(decision.args)
            result = {**result, "note": "the engineer edited the arguments before approving",
                      "args_used": decision.args}
        ui.tag("human", ui.badge(decision.verdict.upper(), "green") + " " + ui.c("executed → ", "gray")
               + ui.shorten(json.dumps(result, ensure_ascii=False), ui.WIDTH - 30), "green")
        return result
