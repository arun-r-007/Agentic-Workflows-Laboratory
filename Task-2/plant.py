"""
plant.py - A simulated rooftop hybrid solar plant.

  2 PV strings (PV1, PV2), 10 x 500 W panels each  = 10 kWp
  10 kW hybrid inverter + 10 kWh lithium battery, connected to a 230 V grid

Each scenario sets up one real-world problem. The numbers follow simple physics
(irradiance, temperature, string voltage x current), so the agent has to reason
about the data the same way an O&M engineer would. Nothing here talks to real
hardware: commands only change this simulated plant.
"""
import copy
import random

RATED_KW = 10.0          # inverter AC rating
STRING_KWP = 5.0         # each string: 10 panels x 500 W
VMP, VOC = 410.0, 488.0  # string voltage at max power / open circuit (hot day)
BATTERY_KWH = 10.0
GRID_TRIP_BASE_V = 247.0        # street voltage before this house exports
GRID_TRIP_RISE_V_PER_KW = 2.72  # weak rural line: volts added per kW exported

GOOD_TOU = [
    {"start": "22:00", "end": "06:00", "action": "charge_from_grid", "target_soc": 80},
    {"start": "18:00", "end": "22:00", "action": "discharge", "target_soc": 20},
]

TARIFF = {
    "currency": "INR",
    "note": "illustrative time-of-day tariff",
    "slots": [
        {"start": "06:00", "end": "18:00", "name": "normal", "rate_per_kwh": 7.00},
        {"start": "18:00", "end": "22:00", "name": "peak", "rate_per_kwh": 9.50},
        {"start": "22:00", "end": "06:00", "name": "off-peak", "rate_per_kwh": 5.00},
    ],
    "export_rate_per_kwh": 3.10,
}


def expected_kw(irradiance, ambient_c):
    """What a clean, healthy 10 kWp array should make right now."""
    cell_c = ambient_c + irradiance / 800 * 25           # panels run hotter than the air
    temp_loss = 1 - 0.0035 * (cell_c - 25)                # ~0.35 % per degree above 25 C
    return round(min(RATED_KW, 2 * STRING_KWP * irradiance / 1000 * temp_loss * 0.88), 2)


SCENARIOS = {
    "soiling": {
        "title": "Output slowly falling for two weeks",
        "story": "The owner says the bill went up this month. No alarms on the inverter.",
        "irradiance": 880, "ambient": 33, "cloud": 5,
        "string_factor": (0.74, 0.72), "days_since_rain": 38, "rain_forecast_mm": [0, 0],
        "history": "gradual",
    },
    "string_fault": {
        "title": "Half the array went quiet yesterday",
        "story": "Generation dropped suddenly yesterday. The inverter shows no alarm.",
        "irradiance": 900, "ambient": 32, "cloud": 0,
        "string_factor": (0.96, 0.0), "days_since_rain": 6, "rain_forecast_mm": [0, 2],
        "history": "sudden",
    },
    "battery_tou": {
        "title": "Electricity bill high although solar is fine",
        "story": "Solar output looks normal but the grid bill went up a lot after a service visit.",
        "irradiance": 860, "ambient": 31, "cloud": 10,
        "string_factor": (0.95, 0.95), "days_since_rain": 9, "rain_forecast_mm": [0, 0],
        "history": "normal", "tou": [
            {"start": "18:00", "end": "22:00", "action": "charge_from_grid", "target_soc": 100},
            {"start": "06:00", "end": "10:00", "action": "discharge", "target_soc": 20},
        ],
    },
    "grid_trip": {
        "title": "Inverter keeps switching off at midday",
        "story": "Neighbours also have solar. The inverter turns off and on again around noon.",
        "irradiance": 940, "ambient": 30, "cloud": 0,
        "string_factor": (0.96, 0.95), "days_since_rain": 12, "rain_forecast_mm": [0, 0],
        "history": "trips",
    },
    "cloudy_day": {
        "title": "Owner worried about low output today",
        "story": "Output is far below the usual noon value. The owner asks if something is broken.",
        "irradiance": 260, "ambient": 26, "cloud": 85,
        "string_factor": (0.95, 0.96), "days_since_rain": 0, "rain_forecast_mm": [14, 6],
        "history": "normal",
    },
}


class Plant:
    def __init__(self, scenario: str, seed: int = 7):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choose from {list(SCENARIOS)}")
        self.scenario = scenario
        self.s = SCENARIOS[scenario]
        self.rng = random.Random(seed)
        self.config = {
            "work_mode": "self_consumption",
            "export_limit_kw": 10.0,
            "tou_schedule": copy.deepcopy(self.s.get("tou", GOOD_TOU)),
        }
        self.tickets, self.messages = [], []

    # ---------------- read-only data ----------------
    def overview(self):
        return {
            "plant": "SS-ROOF-017 (simulated)",
            "location": "Coimbatore, Tamil Nadu",
            "pv": "2 strings x 10 panels x 500 W = 10 kWp",
            "inverter": "10 kW hybrid inverter (single phase, 230 V)",
            "battery": f"{BATTERY_KWH:.0f} kWh lithium (LFP)",
            "commissioned": "2024-03-14",
            "last_panel_cleaning_days_ago": 41 if self.scenario == "soiling" else 12,
            "owner_report": self.s["story"],
        }

    def weather(self):
        return {
            "local_time": "12:40",
            "irradiance_w_m2": self.s["irradiance"],
            "ambient_temp_c": self.s["ambient"],
            "cloud_cover_pct": self.s["cloud"],
            "days_since_last_rain": self.s["days_since_rain"],
            "rain_forecast_mm_next_2_days": self.s["rain_forecast_mm"],
        }

    def telemetry(self):
        irr, amb = self.s["irradiance"], self.s["ambient"]
        per_string = expected_kw(irr, amb) / 2
        strings = {}
        for name, f in zip(("PV1", "PV2"), self.s["string_factor"]):
            p = per_string * f
            if f == 0:   # open circuit: voltage present, no current
                strings[name] = {"voltage_v": VOC, "current_a": 0.0, "power_kw": 0.0}
            else:
                v = VMP - (1 - f) * 25
                strings[name] = {"voltage_v": round(v, 1), "current_a": round(p * 1000 / v, 2),
                                 "power_kw": round(p, 2)}
        pv_kw = sum(s["power_kw"] for s in strings.values())
        ac_kw = round(pv_kw * 0.97, 2)
        limit = self.config["export_limit_kw"]
        load_kw = 1.9
        battery_kw = -1.2 if self.scenario != "battery_tou" else -0.4   # minus = charging
        export_kw = round(min(limit, max(0.0, ac_kw - load_kw + battery_kw)), 2)
        # Voltage at the meter = street voltage + rise caused by pushing power up the cable.
        # On the grid_trip feeder the street voltage is already high and the line is weak.
        base_v, rise_per_kw = (GRID_TRIP_BASE_V, GRID_TRIP_RISE_V_PER_KW) if self.scenario == "grid_trip" \
            else (234.8, 0.45)
        grid_v = round(base_v + rise_per_kw * export_kw, 1)
        return {
            "local_time": "12:40",
            "inverter_status": "running",
            "strings": strings,
            "pv_power_kw": round(pv_kw, 2),
            "ac_output_kw": ac_kw,
            "house_load_kw": load_kw,
            "battery": {"soc_pct": 64, "power_kw": battery_kw, "temp_c": 29},
            "grid": {"voltage_v": grid_v, "frequency_hz": 50.02, "export_kw": export_kw,
                     "voltage_before_export_today_v": base_v},
            "expected_pv_kw_if_clean_and_healthy": expected_kw(irr, amb),
        }

    def alarms(self, hours=24):
        if self.scenario != "grid_trip":
            return {"hours": hours, "alarms": []}
        times = ["11:02", "11:19", "11:41", "12:03", "12:20", "12:38", "13:05", "13:27", "13:58"]
        return {"hours": hours, "alarms": [
            {"time": t, "code": "F13", "text": "Grid over-voltage, inverter disconnected",
             "grid_voltage_v": round(254.1 + self.rng.random() * 3.5, 1),
             "trip_limit_v": 253.0, "reconnected_after_s": 300}
            for t in times]}

    def history(self, days=14):
        rows = []
        for d in range(days, 0, -1):
            expected = round(48 + self.rng.uniform(-4, 4), 1)
            kind = self.s["history"]
            if kind == "gradual":
                f = 0.96 - (days - d) / (days - 1) * 0.24
            elif kind == "sudden":
                f = 0.95 + self.rng.uniform(-0.02, 0.02) if d > 2 else 0.51
            elif kind == "trips":
                f = 0.95 if d > 5 else 0.80 + self.rng.uniform(-0.03, 0.03)
            else:
                f = 0.95 + self.rng.uniform(-0.02, 0.02)
            row = {"day": f"D-{d}", "expected_kwh": expected, "actual_kwh": round(expected * f, 1)}
            if self.scenario == "battery_tou":
                row["grid_import_peak_hours_kwh"] = 7.8 if d <= 10 else 0.6
            rows.append(row)
        if self.scenario == "battery_tou":
            return {"days": rows, "note": "installer service visit on D-10"}
        return {"days": rows}

    def get_config(self):
        return copy.deepcopy(self.config)

    def tariff(self):
        return copy.deepcopy(TARIFF)

    # ---------------- commands (only run after a human approves) ----------------
    def set_export_limit(self, kw):
        self.config["export_limit_kw"] = float(kw)
        return {"ok": True, "export_limit_kw": float(kw)}

    def set_tou_schedule(self, slots):
        self.config["tou_schedule"] = copy.deepcopy(slots)
        return {"ok": True, "tou_schedule": slots}

    def set_work_mode(self, mode):
        self.config["work_mode"] = mode
        return {"ok": True, "work_mode": mode}

    def dispatch_technician(self, issue, priority, checklist):
        ticket = {"ticket_id": f"OM-{2400 + len(self.tickets) + 1}", "issue": issue,
                  "priority": priority, "checklist": checklist, "status": "assigned"}
        self.tickets.append(ticket)
        return {"ok": True, **ticket}

    def notify_owner(self, message):
        self.messages.append(message)
        return {"ok": True, "delivered_to": "plant owner (simulated SMS/WhatsApp)"}
