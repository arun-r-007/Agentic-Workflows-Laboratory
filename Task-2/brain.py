"""
brain.py - Decides the agent's next step.

LLMBrain   a real model (OpenRouter / Anthropic / OpenAI / Ollama) chooses each tool call
           and writes the final report. It replies with one JSON object per step.
MockBrain  no model: a rule-based O&M engineer written in Python, so the whole agent
           (and the human approval flow) can be shown offline with no API key.

Both return the same step format:
  {"thought": "...", "tool": "get_weather", "args": {}}
  {"thought": "...", "tool": "set_export_limit", "args": {"kw": 6},
   "reason": "...", "expected_impact": "..."}           <- action: goes to the human
  {"thought": "...", "final": "markdown report"}
"""
import json
import re

from llm import LLMError, chat
from plant import GOOD_TOU
from tools import catalogue

SYSTEM = """You are SolarSentinel, an operations & maintenance (O&M) agent for a rooftop solar plant.
Your goal: find out what is wrong (if anything), prove it with data, and fix it safely.

TOOLS
{tools}

RULES
1. Reply with exactly ONE JSON object per turn and nothing else. One step per turn.
   Use a tool:   {{"thought": "...", "tool": "<name>", "args": {{...}}}}
   Action tool:  {{"thought": "...", "tool": "<name>", "args": {{...}},
                   "reason": "evidence with numbers", "expected_impact": "what changes"}}
   Finish:       {{"thought": "...", "final": "<markdown report>"}}
   "final" is NOT a tool: put it at the top level, never inside args.
2. "reason" and "expected_impact" go at the top level, never inside args.
3. Gather evidence with read tools first (the system refuses any action until you have read
   get_live_telemetry and get_config). Compare actual output with the expected value for
   today's sunlight before deciding anything. Use ONLY numbers that appear in tool results;
   never invent values. Money is in Indian rupees (₹).
4. Actions run ONLY if the human engineer approves. If they reject, read their reason,
   never repeat the same action, and adapt your plan.
5. Prefer the least disruptive fix. Do not change settings unrelated to the problem.
   If nothing is wrong, say so and only reassure the owner.
6. After an approved settings change, read the data again to check it worked.
7. The final report has these sections: ## Diagnosis, ## Evidence, ## Actions
   (each with the human's decision), ## Follow-up. Keep it short and concrete."""


def parse_json(text: str) -> dict:
    """Pull the FIRST JSON object out of a model reply. Copes with ``` fences, words
    around it, several objects in one reply, and raw line breaks inside strings."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    decoder = json.JSONDecoder(strict=False)          # strict=False: allow raw newlines in strings
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = decoder.raw_decode(text, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    raise json.JSONDecodeError("no JSON object found", text, 0)


def ui_short(e):
    return str(e).split(":")[0][:60]


class LLMBrain:
    def __init__(self, task: str):
        self.system = SYSTEM.format(tools=catalogue())
        self.messages = [{"role": "user", "content": task}]

    def next(self, agent) -> dict:
        if 0 < getattr(agent, "steps_left", 99) <= 3:
            self.messages.append({"role": "user", "content": f"Only {agent.steps_left} steps left. "
                                  'Finish now: {"thought": "...", "final": "<markdown report>"}'})
        for attempt in range(3):
            reply = chat(self.messages, self.system)
            try:
                step = parse_json(reply)
                if not isinstance(step, dict) or not ("tool" in step or "final" in step):
                    raise ValueError("needs a 'tool' or 'final' key")
                self.messages.append({"role": "assistant", "content": json.dumps(step)})
                return step
            except (json.JSONDecodeError, ValueError) as e:
                from ui import warn
                warn(f"model reply was not valid JSON ({ui_short(e)}), asking again")
                self.messages.append({"role": "assistant", "content": reply})
                self.messages.append({"role": "user", "content":
                                      f"That was not valid. {e}. Reply with ONE JSON object only."})
        raise LLMError("The model did not return valid JSON three times in a row.")

    def observe(self, tool, args, result):
        self.messages.append({"role": "user", "content":
                              f"RESULT of {tool}({json.dumps(args)}):\n{json.dumps(result)}"})


# ======================================================================
#   Offline brain: the same reasoning an O&M engineer would do, as rules
# ======================================================================
READ_PLAN = [
    ("get_plant_overview", {}, "First, what plant is this and what did the owner report?"),
    ("get_live_telemetry", {}, "Check live output per string against what today's sun should give."),
    ("get_weather", {}, "Is low output explained by weather (cloud, heat) or not?"),
    ("get_alarms", {"hours": 24}, "Any inverter faults in the last 24 hours?"),
    ("get_generation_history", {"days": 14}, "Sudden drop or slow decline? The shape tells the cause."),
    ("get_config", {}, "Check the settings too: a wrong setting can cost money without any alarm."),
    ("get_tariff", {}, "Need the tariff to put a rupee value on any loss."),
]


def _in_slot(minute, start, end):
    a, b = (int(x[:2]) * 60 + int(x[3:]) for x in (start, end))
    return a <= minute < b if a < b else minute >= a or minute < b


class MockBrain:
    def __init__(self):
        self.reads = list(READ_PLAN)
        self.queue = None          # actions planned after diagnosis
        self.findings = []
        self.verify = []           # reads to repeat after approved changes
        self.verified = False

    def observe(self, tool, args, result):
        pass                       # the agent keeps observations; nothing extra to store

    def next(self, agent) -> dict:
        if self.reads:
            tool, args, thought = self.reads.pop(0)
            return {"thought": thought, "tool": tool, "args": args}
        if self.queue is None:
            self.queue = self._diagnose(agent.obs)
            return {"thought": "Evidence collected. Diagnosis: " + " | ".join(f["title"] for f in self.findings)
                    + ". Now proposing fixes, each one needs the engineer's approval.",
                    "tool": None}
        if self.queue:
            return self.queue.pop(0)
        approved_change = any(a["verdict"] in ("approved", "edited") and a["tool"].startswith("set_")
                              for a in agent.actions)
        if approved_change and not self.verified:
            self.verified = True
            self.verify = [("get_config", {}), ("get_live_telemetry", {})]
        if self.verify:
            tool, args = self.verify.pop(0)
            thought = ("Approved change applied. Reading the settings back to verify." if tool == "get_config"
                       else "And the live readings, to see the effect on the plant.")
            return {"thought": thought, "tool": tool, "args": args}
        return {"thought": "All steps done. Writing the report.", "final": self._report(agent)}

    # ---------------------------------------------------------------
    def _diagnose(self, o):
        tel, w, cfg = o["get_live_telemetry"], o["get_weather"], o["get_config"]
        alarms, days = o["get_alarms"]["alarms"], o["get_generation_history"]["days"]
        tariff = o["get_tariff"]
        rate = {s["name"]: s["rate_per_kwh"] for s in tariff["slots"]}
        s = tel["strings"]
        expected, actual = tel["expected_pv_kw_if_clean_and_healthy"], tel["pv_power_kw"]
        ratio = actual / expected if expected else 1
        (hi_n, hi), (lo_n, lo) = max(s.items(), key=lambda kv: kv[1]["power_kw"]), \
            min(s.items(), key=lambda kv: kv[1]["power_kw"])
        recent = sum(d["actual_kwh"] for d in days[-7:])
        recent_exp = sum(d["expected_kwh"] for d in days[-7:])
        early = sum(d["actual_kwh"] / d["expected_kwh"] for d in days[:3]) / 3
        late = sum(d["actual_kwh"] / d["expected_kwh"] for d in days[-3:]) / 3
        actions = []

        # 1. One string dead while the other works -> open circuit
        if hi["power_kw"] > 0.5 and lo["power_kw"] < 0.2 * hi["power_kw"]:
            drop_day = next((d["day"] for d in days if d["actual_kwh"] / d["expected_kwh"] < 0.7), "recently")
            self.findings.append({
                "title": f"{lo_n} string open circuit",
                "evidence": [
                    f"{lo_n} makes {lo['power_kw']} kW while {hi_n} makes {hi['power_kw']} kW "
                    f"under the same sun ({w['irradiance_w_m2']} W/m²).",
                    f"{lo_n} shows {lo['voltage_v']} V but {lo['current_a']} A: voltage with no current "
                    "means the circuit is open (string fuse, MC4 connector or DC isolator), "
                    "not dirt or shade (those lower current, not to zero).",
                    f"Daily energy fell to about half on {drop_day}: a sudden fault, not slow wear.",
                    "The inverter raised no alarm, so the owner would not have known.",
                ]})
            lost = round(recent_exp - recent)
            actions += [
                {"thought": "This needs hands on the roof. Proposing a high-priority technician visit.",
                 "tool": "dispatch_technician",
                 "args": {"issue": f"{lo_n} string: 0 A at {lo['voltage_v']} V (open circuit)",
                          "priority": "high",
                          "checklist": [f"Isolate DC and check {lo_n} string fuse",
                                        f"Inspect {lo_n} MC4 connectors for burn marks or looseness",
                                        "Check the DC isolator position",
                                        f"Measure {lo_n} Voc and Isc after repair; expect ~Isc 13 A"]},
                 "reason": f"{lo_n} delivers 0 A with {lo['voltage_v']} V present while {hi_n} is normal.",
                 "expected_impact": f"Restores ~{hi['power_kw']} kW at noon. About {lost} kWh "
                                    f"(≈ ₹{lost * rate['normal']:.0f}) already lost in the last 7 days."},
                {"thought": "The owner should hear what is happening, in plain words.",
                 "tool": "notify_owner",
                 "args": {"message": f"Hello, our monitoring found that one of your two panel strings ({lo_n}) "
                                     "stopped producing yesterday. A technician has been booked. Your system "
                                     "is safe and still running on the other string."},
                 "reason": "Owner noticed the drop and is waiting for an answer.",
                 "expected_impact": "Owner informed; fewer support calls."},
            ]

        # 2. Repeated grid over-voltage trips -> lower export, escalate to utility
        ov = [a for a in alarms if a["code"] == "F13"]
        if len(ov) >= 3:
            peak_v = max(a["grid_voltage_v"] for a in ov)
            limit = ov[0]["trip_limit_v"]
            self.findings.append({
                "title": "Grid over-voltage trips",
                "evidence": [
                    f"{len(ov)} F13 'grid over-voltage' trips between {ov[0]['time']} and {ov[-1]['time']}, "
                    f"up to {peak_v} V (trip limit {limit} V).",
                    f"Grid is at {tel['grid']['voltage_v']} V right now with export {tel['grid']['export_kw']} kW. "
                    "Trips happen only at midday, when this house and the neighbours all export the most.",
                    f"Each trip stops output for {ov[0]['reconnected_after_s'] // 60} min; daily energy "
                    "is ~20 % below expected for the last 5 days.",
                    "The PV side is healthy: both strings are balanced and near expected.",
                ]})
            g = tel["grid"]
            rise = (g["voltage_v"] - g["voltage_before_export_today_v"]) / max(g["export_kw"], 0.1)
            target_v = limit - 1.5                                   # keep a 1.5 V safety margin
            kw = max(0.5, int((target_v - g["voltage_before_export_today_v"]) / rise * 2) / 2)  # round down to 0.5
            self.trip_limit_v, self.safe_kw = limit, kw
            self.findings[-1]["evidence"].append(
                f"Voltage rise from exporting: ({g['voltage_v']} − {g['voltage_before_export_today_v']} V) "
                f"÷ {g['export_kw']} kW = {rise:.2f} V per kW, so export must stay at or below "
                f"{kw} kW to keep the meter under {target_v} V.")
            actions += [
                {"thought": f"Sending less power out lowers the voltage rise on the cable. The data says "
                            f"{rise:.2f} V per kW, so {kw} kW keeps us under the trip limit with margin.",
                 "tool": "set_export_limit", "args": {"kw": kw},
                 "reason": f"{len(ov)} trips today; meter at {g['voltage_v']} V vs {limit} V trip limit "
                           f"while exporting {g['export_kw']} kW.",
                 "expected_impact": f"Meter voltage ≈ {g['voltage_before_export_today_v'] + rise * kw:.1f} V, "
                                    "so the inverter stays on. Trade-off: up to "
                                    f"{g['export_kw'] - kw:.1f} kW less export (₹3.10/kWh) instead of 5-minute "
                                    "full shutdowns that also stop powering the house."},
                {"thought": "The real cause is the local transformer voltage. Only the utility can fix that.",
                 "tool": "notify_owner",
                 "args": {"message": "Your inverter switched off several times today because the street grid "
                                     "voltage went above the safe limit (up to "
                                     f"{peak_v} V). We reduced export to keep it running. Please register a "
                                     "complaint with your electricity board to adjust the transformer; "
                                     "we can share the data log as proof."},
                 "reason": "The lasting fix (transformer tap change) needs the owner to contact the utility.",
                 "expected_impact": "Starts the permanent fix; export limit can go back to 10 kW after."},
            ]

        # 3. Battery set to charge from the grid at peak price
        peak = next(t for t in tariff["slots"] if t["name"] == "peak")
        p_start = int(peak["start"][:2]) * 60 + int(peak["start"][3:])
        bad = [t for t in cfg["tou_schedule"] if t["action"] == "charge_from_grid"
               and _in_slot(p_start, t["start"], t["end"])]
        if bad:
            peak_kwh = days[-1].get("grid_import_peak_hours_kwh", 0)
            extra = peak_kwh * (rate["peak"] - rate["off-peak"])
            self.findings.append({
                "title": "Battery charging from grid at peak price",
                "evidence": [
                    f"Schedule charges the battery from the grid {bad[0]['start']}-{bad[0]['end']}, "
                    f"exactly the peak slot (₹{rate['peak']}/kWh).",
                    "Solar output is normal: the problem is the setting, not the hardware.",
                    f"Peak-hour grid import jumped from 0.6 to {peak_kwh} kWh/day right after the "
                    "installer visit on D-10.",
                    f"Charging at peak instead of off-peak (₹{rate['off-peak']}) costs about "
                    f"₹{extra:.0f}/day extra (≈ ₹{extra * 30:.0f}/month).",
                ]})
            actions += [
                {"thought": "Restore the standard schedule: charge cheap at night, use the battery at peak.",
                 "tool": "set_tou_schedule", "args": {"slots": [dict(t) for t in GOOD_TOU]},
                 "reason": f"Current schedule buys grid power at the most expensive time "
                           f"({bad[0]['start']}-{bad[0]['end']}).",
                 "expected_impact": f"Saves ≈ ₹{extra:.0f}/day; battery covers the evening peak instead."},
            ]

        # 4. Everything low by the same amount, slowly, no rain -> dirty panels
        balanced = lo["power_kw"] > 0.85 * hi["power_kw"]
        if not self.findings and ratio < 0.85 and balanced and w["days_since_last_rain"] >= 14 \
                and early - late > 0.1:
            lost = round(recent_exp - recent)
            self.findings.append({
                "title": "Panel soiling (dust)",
                "evidence": [
                    f"Output is {actual} kW vs {expected} kW expected for {w['irradiance_w_m2']} W/m² "
                    f"({ratio:.0%}), on a clear day ({w['cloud_cover_pct']} % cloud).",
                    f"Both strings are equally low ({s['PV1']['power_kw']} / {s['PV2']['power_kw']} kW): "
                    "a whole-array cause, not a wiring fault. No alarms.",
                    f"Performance fell slowly from {early:.0%} to {late:.0%} over 14 days.",
                    f"No rain for {w['days_since_last_rain']} days and none forecast; last cleaning "
                    f"{o['get_plant_overview']['last_panel_cleaning_days_ago']} days ago.",
                ]})
            actions += [
                {"thought": "Cleaning is cheap compared with the energy being lost. Proposing a visit.",
                 "tool": "dispatch_technician",
                 "args": {"issue": "Panel cleaning: array ~25 % below expected, dust build-up",
                          "priority": "normal",
                          "checklist": ["Clean all 20 panels with soft brush and water (no detergent)",
                                        "Clean early morning or evening, not on hot glass",
                                        "Photo before/after for the owner",
                                        "Note bird droppings or cracked glass if seen"]},
                 "reason": f"Even 25 % loss on both strings, slow decline, {w['days_since_last_rain']} dry days.",
                 "expected_impact": f"Recovers ~{expected - actual:.1f} kW at noon. Already lost "
                                    f"≈ {lost} kWh (≈ ₹{lost * rate['normal']:.0f}) in the last 7 days."},
            ]

        # 5. Nothing wrong: low output is just the weather
        if not self.findings:
            self.findings.append({
                "title": "No fault: output matches the weather",
                "evidence": [
                    f"Sunlight is only {w['irradiance_w_m2']} W/m² with {w['cloud_cover_pct']} % cloud.",
                    f"For that sunlight a healthy array should make {expected} kW; it makes {actual} kW "
                    f"({ratio:.0%}). That is normal.",
                    "Both strings are balanced, no alarms, settings are correct, history is steady.",
                ]})
            actions += [
                {"thought": "No repair needed, but the worried owner deserves a clear answer.",
                 "tool": "notify_owner",
                 "args": {"message": "Good news: your solar system is healthy. Output is low today only "
                                     f"because of heavy cloud ({w['cloud_cover_pct']} %). For today's sunlight "
                                     "it is producing exactly what it should."},
                 "reason": "Owner asked if something is broken; data shows it is not.",
                 "expected_impact": "Avoids an unnecessary technician visit (and its cost)."},
            ]
        return actions

    def _report(self, agent):
        out = ["## Diagnosis"]
        out += [f"- **{f['title']}**" for f in self.findings]
        out.append("\n## Evidence")
        for f in self.findings:
            out += [f"- {e}" for e in f["evidence"]]
        out.append("\n## Actions")
        if not agent.actions:
            out.append("- None proposed.")
        for a in agent.actions:
            word = {"approved": "approved and done", "edited": "approved after the engineer edited it",
                    "rejected": "REJECTED by the engineer", "blocked": "BLOCKED by a safety rule"}[a["verdict"]]
            line = f"- `{a['tool']}`: {word}"
            if a.get("note"):
                line += f" (\"{a['note']}\")"
            out.append(line)
        if self.verified:
            cfg, tel = agent.obs["get_config"], agent.obs["get_live_telemetry"]
            out.append("\n## Verification (data read again after the change)")
            out.append(f"- Export limit now {cfg['export_limit_kw']} kW; battery schedule: "
                       + "; ".join(f"{t['start']}-{t['end']} {t['action']}" for t in cfg["tou_schedule"]) + ".")
            if getattr(self, "trip_limit_v", None):
                v = tel["grid"]["voltage_v"]
                if v < self.trip_limit_v:
                    out.append(f"- Meter voltage now {v} V, below the {self.trip_limit_v} V trip limit. ✔")
                else:
                    out.append(f"- Meter voltage still {v} V, ABOVE the {self.trip_limit_v} V trip limit. "
                               f"The approved value is too high: the data supports at most {self.safe_kw} kW.")
        out.append("\n## Follow-up")
        rejected = [a for a in agent.actions if a["verdict"] == "rejected"]
        for a in rejected:
            out.append(f"- `{a['tool']}` was not done. Re-check this issue at the next review.")
        if any(a["tool"] == "set_export_limit" and a["verdict"] != "rejected" for a in agent.actions):
            out.append("- Put the export limit back to 10 kW once the utility fixes the transformer voltage.")
        if any(a["tool"] == "dispatch_technician" and a["verdict"] != "rejected" for a in agent.actions):
            out.append("- Compare string currents after the visit to confirm the fix.")
        if len(out) and out[-1] == "\n## Follow-up":
            out.append("- Keep normal monitoring.")
        return "\n".join(out)
