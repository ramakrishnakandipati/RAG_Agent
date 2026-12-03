import json
from agent import chat as C
from agent.graph import run_agent, stream_agent
from agent.scenarios import build_scenarios
from tests.test_guardrails_and_graph import _patch


def test_offline_intent_for_flow_booking_and_follow_up():
    i, meta = C.parse_intent("Run the parity breach flow")
    assert meta["mode"] == "offline_fallback" and i.action == "run" and i.scenario_id == "parity_breach"
    i, _ = C.parse_intent("Process booking b0000123 for post-stay")
    assert (i.action, i.booking_id, i.window, i.scenario_id) == ("run", "B0000123", "post_stay", None)
    i, _ = C.parse_intent("run it again on-property", {"booking_id": "B0000123", "window": "post_stay"})
    assert (i.booking_id, i.window) == ("B0000123", "on_property")
    i, _ = C.parse_intent("what happened to run 3f2a9c1b7d10?")
    assert (i.action, i.run_id) == ("status", "3f2a9c1b7d10")
    assert C.parse_intent("hello")[0].action == "help"


def test_ids_invented_by_the_llm_are_discarded(monkeypatch):
    _patch(monkeypatch, [json.dumps({"action": "run", "booking_id": "B0000001", "run_id": "aaaaaaaaaaa1"})])
    i, meta = C.parse_intent("run a booking please")
    assert meta["mode"] == "live" and i.booking_id is None and i.run_id is None
    assert C.resolve_webhook(i)[0] is None


def test_unknown_booking_is_not_run():
    wh, reason = C.resolve_webhook(C.ChatIntent(action="run", booking_id="B9999999"))
    assert wh is None and "not in the dataset" in reason


def test_stream_agent_matches_run_agent_and_status_is_found():
    wh = next(s for s in build_scenarios() if s["id"] == "parity_breach")["webhook"]
    events = list(stream_agent(wh))
    final = events[-1][2]; direct = run_agent(wh)
    assert events[-1][0] == "final" and final["final_offer_id"] == direct["final_offer_id"]
    assert [(g["node"], g["phase"], g["passed"]) for g in final["gates"]] == [(g["node"], g["phase"], g["passed"]) for g in direct["gates"]]
    assert [n for k, n, _ in events if k == "node"] == [t["node"] for t in final["trace"]]
    assert final["run_id"] in C.summarize(final)
    status = C.lookup_status(run_id=final["run_id"])
    assert f"{len(final['gates'])}/{len(final['gates'])} passed" in status and wh["booking_id"] in status
    assert "No logged run" in C.lookup_status(run_id="000000000000")


def test_follow_up_keeps_previous_target_even_if_llm_guesses_a_flow(monkeypatch):
    _patch(monkeypatch, [json.dumps({"action": "run", "scenario_id": "post_stay_winback", "window": "post_stay"})])
    i, _ = C.parse_intent("run it again for post-stay", {"booking_id": "B0000046", "scenario_id": "parity_breach", "window": "pre_arrival"})
    assert (i.booking_id, i.scenario_id, i.window) == ("B0000046", "parity_breach", "post_stay")
