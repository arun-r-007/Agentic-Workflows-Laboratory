# Task 2 – SolarSentinel AI
### Solar Plant Fault Diagnosis with Human-Approved Remote Control

An AI agent that investigates problems in a rooftop solar plant the way an O&M (operations & maintenance) engineer would. It reads the live data, works out the root cause with numbers, and proposes a fix.
**It never changes the plant, spends money or contacts anyone without a human engineer's approval.**

Built in **plain Python**, standard library only, with no agent framework, like Task 1.

---

## 1. The real problem

India has lakhs of rooftop solar systems under PM Surya Ghar and similar schemes. Most owners only find out something is wrong when the electricity bill arrives. The usual causes are:

| Problem | Why nobody notices |
|---|---|
| Dust on panels (soiling) | Output falls **slowly**, 1–2 % a week. No alarm, ever. |
| A string fuse or connector fails | Half the array goes to **0 A**, but the inverter often raises **no alarm**. |
| Wrong battery setting after a service visit | Hardware is fine; the battery buys grid power at the **peak price**. Only the bill shows it. |
| Grid over-voltage (many solar homes on one transformer) | Inverter **switches off for 5 minutes**, several times every sunny noon. |
| Cloudy day | Not a fault at all, but the owner calls anyway. A technician visit is wasted money. |

Inverter cloud platforms already let you change settings remotely. That makes an AI agent possible, and it also makes one **dangerous**. A wrong export limit, battery schedule or work mode can trip the home's supply, damage the battery or break grid rules. So this is a real case for **human in the loop**: the AI does the slow analysis, and the engineer makes the decision.

---

## 2. What the agent does

```
  alert / owner complaint
          │
          ▼
  ┌──────────────── AGENT LOOP (agent.py) ────────────────┐
  │  brain picks next step (LLM or offline rules)          │
  │      │                                                 │
  │      ├── read tool ─────────► runs automatically ──┐   │
  │      │   telemetry, weather, alarms, history,      │   │
  │      │   config, tariff                            │   │
  │      │                                             │   │
  │      └── action tool                               │   │
  │            │                                       │   │
  │            ▼                                       │   │
  │      GUARDRAILS (tools.py) ── unsafe ─► BLOCKED ───┤   │
  │            │ safe                                  │   │
  │            ▼                                       │   │
  │      ╔═══ HUMAN ENGINEER (approval.py) ═══╗        │   │
  │      ║ sees: change now → after, why,     ║        │   │
  │      ║ expected impact, risk level        ║        │   │
  │      ║ [a]pprove  [e]dit  [r]eject+reason ║        │   │
  │      ╚════════════════════════════════════╝        │   │
  │            │ approved / edited → run on plant      │   │
  │            │ rejected → reason goes back to brain ─┤   │
  │            ▼                                       │   │
  │      result ◄──────────────────────────────────────┘   │
  └──────────── repeat until final report ─────────────────┘
          │
          ▼
  verify (read again) → report.md + audit.jsonl
```

### Human-in-the-loop design

| Feature | Where | Why it matters |
|---|---|---|
| **Reads are automatic, actions are gated** | `tools.py` (`kind="read"` / `"action"`) | The AI is free to investigate, but never free to act |
| **Approve / Edit / Reject** | `approval.py` | The engineer can correct a value, not only say yes or no |
| **Rejection reason goes back to the agent** | `agent.py` → `brain.observe()` | The agent re-plans around what the human said |
| **Risk levels** (low / medium / high) | `tools.py` | High-risk changes (work mode) need you to type `APPROVE` |
| **Before → after preview** | `Tool.preview` | The human sees exactly what will change |
| **Guardrails before the human** | `guardrails()` | Unsafe options (export above inverter rating, battery below 10 %, overlapping schedules) never reach the human |
| **No blind changes** | `agent.py` | No action is allowed until live telemetry and config have been read |
| **No nagging** | `agent.py` | The same rejected action can't be proposed again |
| **Allow-list only** | `TOOLS` | Firmware update, factory reset and similar actions don't exist as tools |
| **Verify after acting** | brain | Reads the plant again and reports whether the fix really worked |
| **Audit trail** | `runs/<time>-<scenario>/audit.jsonl` | Every step, every decision, who made it and why |

---

## 3. Files

| File | What it does |
|---|---|
| [`solarsentinel.py`](solarsentinel.py) | Entry point: pick a scenario, run the agent, save the report |
| [`agent.py`](agent.py) | The think → act → observe loop, guardrail checks, audit log |
| [`brain.py`](brain.py) | `LLMBrain` (real model, JSON tool calls) and `MockBrain` (offline rule-based engineer) |
| [`tools.py`](tools.py) | The 12 tools the agent may use, their risk levels and the safety rules |
| [`approval.py`](approval.py) | The human gate: approval card, approve / edit / reject |
| [`plant.py`](plant.py) | Simulated 10 kWp hybrid solar plant with 5 real-world fault scenarios |
| [`llm.py`](llm.py) | `chat()` for Ollama (local, default for Task 2), OpenRouter, Anthropic, OpenAI |
| [`ui.py`](ui.py) | Coloured terminal output (shared with Task 1) |
| [`tests/`](tests/test_solarsentinel.py) | 15 tests for the safety rules and the human gate |

---

## 4. How to run

```bash
cd Task-2

# Offline, no API key: the rule-based brain plays the agent, YOU are the engineer
python solarsentinel.py

# Pick a scenario directly
python solarsentinel.py -s string_fault

# With a real model: runs locally on Ollama (no API key, no daily limit)
#   ollama pull qwen3.5:4b
#   Task-2/.env:  LLM_PROVIDER=ollama  LLM_MODEL=qwen3.5:4b
#   (optional: LLM_REASONING=on lets Qwen think first, slower; OLLAMA_NUM_CTX=16384)

# Scripted human decisions (for demos/tests): a = approve, r:reason = reject, e:{json} = edit
python solarsentinel.py -s grid_trip -d 'e:{"kw": 7};r:I will call the owner myself'

# Show every tool's full JSON result
python solarsentinel.py -s soiling -v

# Tests
python -m unittest discover tests -v
```

| Scenario | Owner says | What the data shows | Fix proposed |
|---|---|---|---|
| `soiling` | "Bill went up this month" | Both strings 25 % low, slow 14-day decline, 38 days without rain | Cleaning visit |
| `string_fault` | "Generation dropped yesterday" | PV2 at **488 V but 0 A** (open circuit), no alarm | High-priority technician with a checklist |
| `battery_tou` | "Solar is fine but the bill is high" | Battery charges from grid **18:00–22:00 (peak ₹9.5)** since a service visit | Restore off-peak charging (saves ≈ ₹1,050/month) |
| `grid_trip` | "Inverter switches off at noon" | 9 × F13 over-voltage trips; 2.72 V rise per kW exported | Export limit worked out from the data + tell the owner to complain to the electricity board |
| `cloudy_day` | "Output is very low, is it broken?" | 85 % cloud; output is 95 % of what that sunlight allows | **No repair**: reassure the owner, saving a wasted visit |

---

## 5. Example: the human corrects the AI, and the AI checks the human

In `grid_trip` the agent works out from the data that export must stay at or below 1.5 kW. The engineer thinks that is too strict and **edits** it to 7 kW:

```
╭─ APPROVAL NEEDED ─ set_export_limit ─────────────────────────────────────╮
  risk   MEDIUM    Limit how much power is sent to the grid.
  why     9 trips today; meter at 256.9 V vs 253.0 V trip limit while exporting 3.64 kW.
  impact  Meter voltage ≈ 251.1 V, so the inverter stays on. Trade-off: up to 2.1 kW less
          export (₹3.10/kWh) instead of 5-minute full shutdowns that also stop powering the house.
  change
     export limit     10.0 kW  →  1.5 kW
  checks  ✔ allowed tool  ✔ arguments within safe limits  ✔ logged for audit
╰──────────────────────────────────────────────────────────────────────────╯
  O&M engineer, [a]pprove / [e]dit / [r]eject ? e:{"kw": 7}
[human]  EDITED  executed → {"ok": true, "export_limit_kw": 7.0, ...}
```

The agent applies the engineer's value, because the human has the final say. It then **reads the plant again** and reports honestly that the edit did not solve the problem:

```
## Verification (data read again after the change)
- Export limit now 7.0 kW ...
- Meter voltage still 256.9 V, ABOVE the 253.0 V trip limit. The approved value is too high:
  the data supports at most 1.5 kW.
```

## 6. Example: a real model adapting to a rejection

This run used a free OpenRouter model. In `battery_tou` the model found the bad schedule and proposed switching it to solar-only. The engineer **rejected** it: *"Owner works night shifts and wants the battery full by 22:00. Keep it full for the night but do not buy grid power at peak."*
The model's next step:

```
[think] Human rejected the TOU change: owner needs battery full by 22:00 for night shift but does
        not want to pay peak grid rates. Must propose a compromise that meets both constraints.
[guard]  BLOCKED  set_tou_schedule: slot 1: action must be one of ('charge_from_grid', 'discharge', 'solar_only')
[think] Safety rules reject 'charge_from_solar' ... Need to use 'solar_only' ...
╭─ APPROVAL NEEDED ─ set_tou_schedule ──────────────
  change  battery schedule  18:00-22:00 charge_from_grid (100%) ...
                         →  12:00-18:00 solar_only (90%); 18:00-22:00 solar_only (90%); ...
```

This shows three layers working together: the **human** gave the constraint, the **guardrail** caught an invalid action the model made up, and the **model** corrected itself.

---

## 7. Going from simulation to a real plant

`plant.py` is the only file that knows about the plant. To connect a real inverter cloud platform, replace its read methods (`telemetry`, `alarms`, `history`, `get_config`) with that platform's API calls. Replace its command methods with the platform's control API. The agent, guardrails, human gate and audit log stay exactly the same.
For a first real deployment, start **read-only**: let the agent diagnose and draft actions, and have the engineer carry them out by hand.

## 8. Limits (honest)

- The plant is simulated. The numbers follow real physics but are not measured data.
- The offline `MockBrain` is hand-written rules for the 5 scenarios. The `LLMBrain` handles anything, but small free models sometimes get the JSON format wrong. The loop forgives format slips (`normalize()`), but never loosens the safety rules.
- Free OpenRouter accounts allow 50 requests a day; one investigation uses about 10–20.
