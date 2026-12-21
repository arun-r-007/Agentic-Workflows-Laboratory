"""
Tests for SolarSentinel: the safety rules and the human gate.
Run from the Task-2 folder:   python -m unittest discover tests -v
No API key needed: everything uses the offline brain or a scripted brain.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ["NO_COLOR"] = "1"

from agent import Agent, Audit, normalize  # noqa: E402
from approval import ApprovalGate       # noqa: E402
from brain import MockBrain, parse_json  # noqa: E402
from plant import GOOD_TOU, Plant       # noqa: E402
from tools import guardrails            # noqa: E402


class ScriptedBrain:
    """Plays back fixed steps, so a test can make the 'agent' try bad things."""
    def __init__(self, steps):
        self.steps = list(steps)
        self.seen = []

    def next(self, agent):
        return self.steps.pop(0) if self.steps else {"final": "done"}

    def observe(self, tool, args, result):
        self.seen.append((tool, result))


def run(scenario, decisions, brain=None):
    plant = Plant(scenario)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        audit = Audit(scenario, root=tmp)
        agent = Agent(plant, brain or MockBrain(), ApprovalGate(plant, decisions), audit)
        report = agent.run()
        with open(audit.path, encoding="utf-8") as f:
            log = [json.loads(line) for line in f]
    return plant, agent, report, log


class Guardrails(unittest.TestCase):
    def setUp(self):
        self.p = Plant("grid_trip")

    def test_export_limit_above_inverter_rating_is_blocked(self):
        self.assertTrue(guardrails("set_export_limit", {"kw": 15}, self.p))
        self.assertFalse(guardrails("set_export_limit", {"kw": 6}, self.p))

    def test_battery_cannot_be_drained_below_floor(self):
        slots = [{"start": "18:00", "end": "22:00", "action": "discharge", "target_soc": 5}]
        self.assertTrue(any("target_soc" in e for e in guardrails("set_tou_schedule", {"slots": slots}, self.p)))

    def test_overlapping_slots_are_blocked(self):
        slots = [{"start": "17:00", "end": "21:00", "action": "discharge", "target_soc": 20},
                 {"start": "20:00", "end": "23:00", "action": "charge_from_grid", "target_soc": 80}]
        self.assertTrue(any("overlap" in e for e in guardrails("set_tou_schedule", {"slots": slots}, self.p)))

    def test_good_schedule_passes(self):
        self.assertEqual(guardrails("set_tou_schedule", {"slots": GOOD_TOU}, self.p), [])

    def test_tools_outside_the_list_do_not_exist(self):
        self.assertTrue(guardrails("firmware_update", {}, self.p))
        self.assertTrue(guardrails("set_work_mode", {"mode": "grid_tie_only"}, self.p))


class Diagnosis(unittest.TestCase):
    """The offline brain finds the right cause in every scenario."""
    CASES = {"soiling": "soiling", "string_fault": "PV2 string open circuit",
             "battery_tou": "peak price", "grid_trip": "over-voltage", "cloudy_day": "No fault"}

    def test_each_scenario(self):
        for scenario, expected in self.CASES.items():
            with self.subTest(scenario):
                _, agent, report, _ = run(scenario, ["a"] * 5)
                self.assertIn(expected, report)
                self.assertTrue(all(a["verdict"] == "approved" for a in agent.actions))


class HumanGate(unittest.TestCase):
    def test_rejected_action_changes_nothing_and_reason_reaches_agent(self):
        plant, agent, report, log = run("battery_tou", ["r:Owner wants to keep it until Monday"])
        self.assertNotEqual(plant.config["tou_schedule"], GOOD_TOU)       # not changed
        self.assertIn("REJECTED", report)
        decision = next(e for e in log if e["event"] == "human_decision")
        self.assertEqual(decision["verdict"], "rejected")
        self.assertEqual(decision["reason"], "Owner wants to keep it until Monday")

    def test_approved_action_is_applied(self):
        plant, *_ = run("battery_tou", ["a"])
        self.assertEqual(plant.config["tou_schedule"], GOOD_TOU)

    def test_edit_uses_engineers_value_and_verification_flags_it(self):
        plant, _, report, _ = run("grid_trip", ['e:{"kw": 7}', "a"])
        self.assertEqual(plant.config["export_limit_kw"], 7.0)
        self.assertIn("ABOVE", report)                                   # verify step catches it

    def test_unsafe_edit_is_refused(self):
        plant, *_ = run("grid_trip", ['e:{"kw": 50}', "a"])
        self.assertEqual(plant.config["export_limit_kw"], 10.0)

    def test_agent_cannot_bypass_gate_or_nag(self):
        steps = [
            {"tool": "get_live_telemetry", "args": {}},
            {"tool": "get_config", "args": {}},
            {"tool": "firmware_update", "args": {}},                            # not allowed at all
            {"tool": "set_export_limit", "args": {"kw": 4}},                    # human rejects
            {"tool": "set_export_limit", "args": {"kw": 4}},                    # same again: blocked
        ]
        plant, agent, _, log = run("grid_trip", ["r:no"], ScriptedBrain(steps))
        self.assertEqual(plant.config["export_limit_kw"], 10.0)
        self.assertEqual([a["verdict"] for a in agent.actions], ["blocked", "rejected", "blocked"])
        self.assertEqual(sum(e["event"] == "human_decision" for e in log), 1)  # asked only once

    def test_no_action_before_reading_the_plant(self):
        steps = [{"tool": "set_export_limit", "args": {"kw": 4}}]
        plant, agent, _, log = run("grid_trip", ["a"], ScriptedBrain(steps))
        self.assertEqual(agent.actions[0]["verdict"], "blocked")
        self.assertIn("no blind changes", agent.actions[0]["note"])
        self.assertFalse(any(e["event"] == "human_decision" for e in log))


class ModelSlips(unittest.TestCase):
    """Real models make format mistakes; they must not break the loop or the safety rules."""
    def test_parse_json_handles_fences_chatter_and_several_objects(self):
        self.assertEqual(parse_json('```json\n{"tool": "get_weather"}\n```')["tool"], "get_weather")
        self.assertEqual(parse_json('Sure! {"final": "ok"} hope it helps')["final"], "ok")
        self.assertEqual(parse_json('{"tool": "a"}\n{"tool": "b"}')["tool"], "a")
        self.assertEqual(parse_json('{"final": "## Diagnosis\nline two"}')["final"], "## Diagnosis\nline two")

    def test_finish_written_as_a_tool_still_finishes(self):
        step = normalize({"tool": "finish", "args": {"final": "## Report"}})
        self.assertEqual(step, {"thought": "", "final": "## Report"})

    def test_reason_inside_args_is_moved_out(self):
        step = normalize({"tool": "set_export_limit", "args": {"kw": 4, "reason": "trips"}})
        self.assertEqual(step["args"], {"kw": 4})
        self.assertEqual(step["reason"], "trips")


if __name__ == "__main__":
    unittest.main()
