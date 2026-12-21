"""
tools.py - Everything the agent is allowed to do, and the safety rules around it.

Two kinds of tools:
  read    look at data. Safe, so the agent runs them on its own.
  action  change the plant or reach a person. NEVER run without a human's approval.

Before an action is even shown to the human, guardrails() checks it against hard
limits (inverter rating, battery health, valid times ...). A proposal that breaks
a limit goes straight back to the agent; the human never sees an unsafe option.
Anything not in this file (firmware update, factory reset, ...) cannot be called.
"""
import re
from dataclasses import dataclass, field
from typing import Callable

from plant import RATED_KW, Plant

WORK_MODES = ("self_consumption", "zero_export", "backup_priority", "grid_tie_only")
TOU_ACTIONS = ("charge_from_grid", "discharge", "solar_only")
PRIORITIES = ("low", "normal", "high", "urgent")
MIN_SOC = 10   # below this an LFP battery ages fast: hard floor


@dataclass
class Tool:
    name: str
    kind: str                       # "read" or "action"
    desc: str
    params: dict = field(default_factory=dict)   # name -> description
    risk: str = "none"              # none / low / medium / high (actions only)
    run: Callable = None            # (plant, args) -> dict
    preview: Callable = None        # (plant, args) -> [(what, now, after)]


def _hhmm(t):
    return isinstance(t, str) and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", t)


def _minutes(t):
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def _covered(slot):
    """Set of minutes a slot covers (handles slots that cross midnight)."""
    a, b = _minutes(slot["start"]), _minutes(slot["end"])
    return set(range(a, b)) if a < b else set(range(a, 1440)) | set(range(0, b))


def guardrails(name: str, args: dict, plant: Plant) -> list[str]:
    """Return a list of problems. Empty list = safe to show to the human."""
    tool = TOOLS.get(name)
    if tool is None:
        return [f"'{name}' is not an allowed tool. Allowed: {', '.join(TOOLS)}"]
    missing = [p for p in tool.params if p not in args]
    if missing:
        return [f"missing argument(s): {', '.join(missing)}"]
    errs = []
    if name == "set_export_limit":
        try:
            kw = float(args["kw"])
            if not 0 <= kw <= RATED_KW:
                errs.append(f"export limit must be between 0 and {RATED_KW} kW (inverter rating)")
        except (TypeError, ValueError):
            errs.append("kw must be a number")
    elif name == "set_work_mode":
        if args["mode"] not in WORK_MODES:
            errs.append(f"mode must be one of {WORK_MODES}")
        if args["mode"] == "grid_tie_only":
            errs.append("grid_tie_only disables battery backup for the home; not allowed remotely")
    elif name == "set_tou_schedule":
        slots = args["slots"]
        if not isinstance(slots, list) or not 1 <= len(slots) <= 6:
            return ["slots must be a list of 1 to 6 time slots"]
        used = set()
        for i, s in enumerate(slots, 1):
            if not isinstance(s, dict):
                errs.append(f"slot {i} must be an object")
                continue
            if not (_hhmm(s.get("start")) and _hhmm(s.get("end"))) or s.get("start") == s.get("end"):
                errs.append(f"slot {i}: start/end must be different HH:MM times")
                continue
            if s.get("action") not in TOU_ACTIONS:
                errs.append(f"slot {i}: action must be one of {TOU_ACTIONS}")
            soc = s.get("target_soc")
            if not isinstance(soc, (int, float)) or not MIN_SOC <= soc <= 100:
                errs.append(f"slot {i}: target_soc must be {MIN_SOC}-100 % (battery health floor)")
            cover = _covered(s)
            if cover & used:
                errs.append(f"slot {i} overlaps another slot")
            used |= cover
    elif name == "dispatch_technician":
        if args["priority"] not in PRIORITIES:
            errs.append(f"priority must be one of {PRIORITIES}")
        if not isinstance(args["checklist"], list) or not args["checklist"]:
            errs.append("checklist must be a non-empty list of steps for the technician")
    elif name == "notify_owner":
        if not str(args["message"]).strip() or len(str(args["message"])) > 600:
            errs.append("message must be 1-600 characters")
    return errs


def _fmt_tou(slots):
    return "; ".join(f"{s['start']}-{s['end']} {s['action']} ({s['target_soc']}%)" for s in slots)


TOOLS = {t.name: t for t in [
    # ---------- read-only: the agent runs these by itself ----------
    Tool("get_plant_overview", "read", "Plant size, equipment, location and the owner's complaint.",
         run=lambda p, a: p.overview()),
    Tool("get_live_telemetry", "read",
         "Live readings now: each PV string's volts/amps/kW, AC output, battery, grid voltage, "
         "and the power a clean healthy array should make right now.",
         run=lambda p, a: p.telemetry()),
    Tool("get_weather", "read", "Sunlight (irradiance), temperature, cloud, days since rain, rain forecast.",
         run=lambda p, a: p.weather()),
    Tool("get_alarms", "read", "Inverter alarm/fault log.", {"hours": "how many hours back, e.g. 24"},
         run=lambda p, a: p.alarms(int(a.get("hours", 24)))),
    Tool("get_generation_history", "read", "Daily actual vs expected energy (kWh).",
         {"days": "number of days, e.g. 14"},
         run=lambda p, a: p.history(int(a.get("days", 14)))),
    Tool("get_config", "read", "Current inverter settings: work mode, export limit, battery time-of-use schedule.",
         run=lambda p, a: p.get_config()),
    Tool("get_tariff", "read", "Electricity tariff by time of day.", run=lambda p, a: p.tariff()),

    # ---------- actions: a human must approve each one ----------
    Tool("set_export_limit", "action", "Limit how much power is sent to the grid.",
         {"kw": f"new limit in kW (0-{RATED_KW})"}, risk="medium",
         run=lambda p, a: p.set_export_limit(a["kw"]),
         preview=lambda p, a: [("export limit", f"{p.config['export_limit_kw']} kW", f"{float(a['kw'])} kW")]),
    Tool("set_tou_schedule", "action", "Replace the battery time-of-use schedule.",
         {"slots": 'list of {"start":"HH:MM","end":"HH:MM","action":"charge_from_grid|discharge|solar_only",'
                   '"target_soc":10-100}'}, risk="medium",
         run=lambda p, a: p.set_tou_schedule(a["slots"]),
         preview=lambda p, a: [("battery schedule", _fmt_tou(p.config["tou_schedule"]), _fmt_tou(a["slots"]))]),
    Tool("set_work_mode", "action", f"Change inverter work mode. One of {WORK_MODES}.",
         {"mode": "new work mode"}, risk="high",
         run=lambda p, a: p.set_work_mode(a["mode"]),
         preview=lambda p, a: [("work mode", p.config["work_mode"], a["mode"])]),
    Tool("dispatch_technician", "action", "Create a field-service ticket and send a technician (costs money).",
         {"issue": "short problem summary", "priority": f"one of {PRIORITIES}",
          "checklist": "list of steps for the technician"}, risk="low",
         run=lambda p, a: p.dispatch_technician(a["issue"], a["priority"], a["checklist"]),
         preview=lambda p, a: [("new ticket", "-", f"[{a['priority']}] {a['issue']}")]
         + [("  step", "", s) for s in a["checklist"]]),
    Tool("notify_owner", "action", "Send a plain-language message to the plant owner.",
         {"message": "the message text"}, risk="low",
         run=lambda p, a: p.notify_owner(a["message"]),
         preview=lambda p, a: [("message to owner", "-", a["message"])]),
]}


def catalogue() -> str:
    """Tool list written into the LLM's system prompt."""
    lines = []
    for t in TOOLS.values():
        args = ", ".join(f"{k}: {v}" for k, v in t.params.items()) or "no arguments"
        gate = "NEEDS HUMAN APPROVAL, risk " + t.risk if t.kind == "action" else "runs automatically"
        lines.append(f"- {t.name}({args})  [{gate}]\n    {t.desc}")
    return "\n".join(lines)
