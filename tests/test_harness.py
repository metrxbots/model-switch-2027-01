import contextlib
import datetime
import errno
import http.server
import io
import json
import math
import os
import random
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import check_scorers  # noqa: E402
import client  # noqa: E402
import compare_with_bfcl  # noqa: E402
import decoys  # noqa: E402
import prepare  # noqa: E402
import report  # noqa: E402
import run  # noqa: E402
import save_baseline  # noqa: E402
import stats  # noqa: E402
import synthetic  # noqa: E402
from arms import build_request  # noqa: E402
from ledger import CACHE_PRICES, PRICES, Busy, Ledger, OverCap, billed, committed_in, cost, list_cost, whole_lines  # noqa: E402
from scorers import score  # noqa: E402

DATA = synthetic.data()


def quiet(function, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        function(*args, **kwargs)
    return out.getvalue()


def ok(model="m", text="{}", usage=(10, 5)):
    return 200, {
        "model": model,
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
    }


def tool_item(kind, accepted, required=(), items=None):
    """A tool item with one parameter, `x`, and the values BFCL accepts for it."""
    detail = {"type": kind, "description": "", **({"items": {"type": items}} if items else {})}
    parameters = {"type": "dict", "required": list(required), "properties": {"x": detail}}
    return {
        "id": "t",
        "subset": "simple_python",
        "messages": [],
        "functions": [{"name": "f", "parameters": parameters}],
        "reference": {"f": {"x": accepted}},
    }


def called(item, **arguments):
    return score("tools", {"text": None, "calls": [("f", json.dumps(arguments))]}, item)


class Stats(unittest.TestCase):
    def test_restricted_estimate_matches_a_brute_force_search(self):
        for b, c, n, delta in ((12, 30, 400, -0.03), (5, 0, 50, 0.02), (40, 44, 900, 0.01)):

            def likelihood(q):
                p = q + delta
                rest = 1 - p - q
                if min(p, q, rest) <= 0:
                    return -math.inf
                return b * math.log(p) + c * math.log(q) + (n - b - c) * math.log(rest)

            q = max((i / 200000 for i in range(1, 100000)), key=likelihood)
            expected = (b - c - n * delta) / math.sqrt(n * (2 * q + delta * (1 - delta)))
            self.assertAlmostEqual(stats._score(b, c, n, delta), expected, places=2)

    def test_at_zero_it_is_mcnemar(self):
        self.assertAlmostEqual(stats._score(30, 12, 500, 0.0), 18 / math.sqrt(42))

    def test_interval_edges_and_symmetry(self):
        low, high = stats.tango_interval(30, 60, 1800)
        self.assertAlmostEqual(abs(stats._score(30, 60, 1800, low)), stats.Z, places=6)
        self.assertAlmostEqual(abs(stats._score(30, 60, 1800, high)), stats.Z, places=6)
        mirrored = stats.tango_interval(60, 30, 1800)
        self.assertAlmostEqual(low, -mirrored[1])
        low, high = stats.tango_interval(0, 0, 100)
        self.assertTrue(low < 0 < high)

    def test_interval_covers_the_truth(self):
        r, covered = random.Random(7), 0
        for _ in range(1500):
            draws = [r.random() for _ in range(400)]
            b, c = sum(d < 0.05 for d in draws), sum(0.05 <= d < 0.13 for d in draws)
            low, high = stats.tango_interval(b, c, 400, z=1.959964)
            covered += low <= -0.03 <= high
        self.assertTrue(0.935 < covered / 1500 < 0.965, covered / 1500)

    def test_every_verdict(self):
        cases = {
            (0.01, 0.02): "better",
            (-0.06, -0.04): "worse by more than 3",
            (-0.02, -0.01): "worse, but by less than 3",
            (-0.05, -0.01): "worse",
            (-0.02, 0.01): "holds",
            (-0.05, 0.01): "not decided",
            # On the edges: "above" and "below" in the preregistration's table are strict.
            (0.0, 0.02): "holds",
            (-0.02, 0.0): "holds",
            (-0.03, 0.01): "not decided",
            (-0.03, -0.01): "worse",
            (-0.05, -0.03): "worse",
        }
        for interval, label in cases.items():
            self.assertEqual(stats.verdict(*interval), label)

    def test_task_difference(self):
        same = {"new_only": 50, "old_only": 60, "n": 1000}
        self.assertFalse(stats.heterogeneity([same] * 3)["depends_on_task"])
        far = {"new_only": 10, "old_only": 150, "n": 1000}
        self.assertTrue(stats.heterogeneity([same, same, far])["depends_on_task"])

    def test_planning_table_in_the_preregistration(self):
        row = stats.planning_row(1800, 0.15)
        self.assertEqual((round(100 * row["half_width"], 1), round(row["chance_at_0"], 2)), (2.4, 0.74))


class Scoring(unittest.TestCase):
    def test_all_120_decoys(self):
        self.assertEqual(check_scorers.check(DATA), [])

    def test_decoys_are_only_made_from_items_they_are_true_for(self):
        self.assertTrue(check_scorers.usable("tools", tool_item("string", ["a"], ["x"])))
        for item in (tool_item("string", ["a", ""], ["x"]), tool_item("string", ["a"]), tool_item("string", [], ["x"])):
            self.assertFalse(check_scorers.usable("tools", item))

    def test_a_broken_scorer_is_caught(self):
        original = check_scorers.score
        try:
            check_scorers.score = lambda task, answer, item: answer is not None
            self.assertTrue(check_scorers.check(DATA))
        finally:
            check_scorers.score = original

    def test_no_slots_is_a_right_answer(self):
        item = {"reference": []}
        self.assertTrue(score("extraction", {"text": '{"slots": []}', "calls": []}, item))
        self.assertFalse(score("extraction", {"text": "{}", "calls": []}, item))

    def test_tool_types(self):
        item = synthetic.tool_item(3)

        def said(**changes):
            arguments = {"city": "delta", "seats": 3, **changes}
            return score("tools", {"text": None, "calls": [("travel_book", json.dumps(arguments))]}, item)

        self.assertTrue(said())
        self.assertTrue(said(price=5))
        self.assertTrue(said(tags=["A", "b"]))
        self.assertFalse(said(seats="3"))
        self.assertFalse(said(seats=3.0))
        self.assertFalse(said(tags=["b", "a"]))

    def test_optional_and_required(self):
        optional = tool_item("integer", [3, ""])
        self.assertTrue(called(optional, x=3))
        self.assertTrue(called(optional))
        self.assertFalse(called(tool_item("integer", [3], ["x"])))
        self.assertFalse(called(tool_item("integer", [3])))

    def test_dictionaries(self):
        item = tool_item("dict", [{"a": [1, 2], "b": ["z", ""]}])
        self.assertTrue(called(item, x={"a": 2, "b": "Z"}))
        self.assertTrue(called(item, x={"a": 1}))
        self.assertFalse(called(item, x={"b": "z"}))
        self.assertFalse(called(item, x={"a": 1, "c": 1}))
        self.assertFalse(called(item, x=[1]))

    def test_lists(self):
        item = tool_item("array", [[1, 2]], items="integer")
        self.assertTrue(called(item, x=[1, 2]))
        for wrong in ([1], [1, 2, 3], [2, 1], [1.0, 2.0], [True, 2], ["1", "2"], [], "1"):
            self.assertFalse(called(item, x=wrong), wrong)
        self.assertTrue(called(tool_item("array", [[1], ""], items="integer"), x=[]))

    def test_lists_of_dictionaries(self):
        accepted = [[{"a": [1]}, {"a": [2]}]]
        item = tool_item("array", accepted, items="dict")
        self.assertTrue(called(item, x=[{"a": 1}, {"a": 2}]))
        for wrong in ([{"a": 1}], [{"a": 2}, {"a": 1}], [1, 2], []):
            self.assertFalse(called(item, x=wrong), wrong)
        self.assertTrue(called(tool_item("array", [*accepted, ""], items="dict"), x=[]))

    def test_a_number_too_big_for_a_float_is_wrong_and_not_a_crash(self):
        self.assertFalse(called(tool_item("float", [5.0]), x=10**400))

    def test_reference_arguments_unpack_one_level(self):
        item = tool_item("dict", [{"a": [{"k": ["literal"]}], "b": [[1, 2]], "c": [""]}])
        self.assertEqual(decoys.reference_arguments(item), {"x": {"a": {"k": ["literal"]}, "b": [1, 2]}})
        item = tool_item("array", [[{"a": [1, 2]}]], items="dict")
        self.assertEqual(decoys.reference_arguments(item), {"x": [{"a": 1}]})

    def test_the_comparison_with_bfcl_reports_a_difference(self):
        items = [synthetic.tool_item(i) for i in range(3)]
        by_name = {json.dumps(i["reference"]): i for i in items}

        def agree(functions, calls, reference, *_):
            answer = {"text": None, "calls": [(n, json.dumps(a)) for c in calls for n, a in c.items()]}
            return {"valid": score("tools", answer, by_name[json.dumps(reference[0])])}

        def crash(*_):
            raise KeyError

        count, found = compare_with_bfcl.compare(types.SimpleNamespace(ast_checker=agree), items)
        self.assertGreater(count, 150)
        self.assertEqual(found, [])
        self.assertTrue(compare_with_bfcl.compare(types.SimpleNamespace(ast_checker=crash), items)[1])

    def test_the_comparison_with_bfcl_respells_text_at_every_depth(self):
        value = {"a": ["it's", 1], "b": {"c": "x"}}
        self.assertEqual(compare_with_bfcl.respell(value, str.upper), {"a": ["IT'S", 1], "b": {"c": "X"}})
        self.assertEqual(compare_with_bfcl.SPELLINGS["quotes swapped"]("it's"), 'it"s')
        self.assertEqual(compare_with_bfcl.SPELLINGS["'-' added"]("ab"), "a-b")
        kinds = [kind for _, _, kind in compare_with_bfcl.cases([synthetic.tool_item(0)])]
        for spelling in compare_with_bfcl.SPELLINGS:
            self.assertTrue(any(k.startswith(spelling) for k in kinds) or spelling == "quotes swapped", spelling)


class Preparing(unittest.TestCase):
    def test_slots_are_read_from_the_annotation(self):
        self.assertEqual(
            prepare.slots_in("wake me at [time : five am] on [date : friday]"), [["time", "five am"], ["date", "friday"]]
        )
        self.assertEqual(prepare.slots_in("set [time : 5:30 pm]"), [["time", "5:30 pm"]])

    def test_parts_do_not_overlap_and_repeat_exactly(self):
        self.assertEqual(DATA, synthetic.data())
        for task, parts in DATA["tasks"].items():
            pilot, main = ({i["id"] for i in parts[p]} for p in ("pilot", "main"))
            examples = {i["id"] for i in DATA["context"]["examples"]} if task == "extraction" else set()
            self.assertEqual(len(pilot), 100)
            self.assertEqual(len(pilot | main | examples), 300)
            self.assertTrue(set(parts["repeated"]) <= main)

    def test_bad_tool_items_are_removed_with_a_reason(self):
        wrong = synthetic.tool_item(4)
        wrong["reference"]["travel.book"]["seats"] = [""]
        self.assertIn("reference", prepare.problem(wrong))
        long_name = synthetic.tool_item(4)
        long_name["functions"][1]["name"] = "x" * 65
        self.assertIn("name", prepare.problem(long_name))
        self.assertIsNone(prepare.problem(synthetic.tool_item(4)))

    def test_schemas_openai_would_refuse_are_removed(self):
        for change in (
            {"type": "array"},
            {"type": "date"},
            {"type": "dict", "properties": {"a": {"type": "array"}}},
            {"type": "dict", "properties": {}, "required": "a"},
            {"type": "dict", "properties": []},
            {"type": "dict", "properties": {"a": {"type": "string"}}, "required": ["a", "a"]},
            {"type": "string", "enum": "a, b"},
            {"type": "string", "enum": []},
            {"type": ["string", "null"]},
        ):
            item = synthetic.tool_item(4)
            # In the function that is not called: OpenAI reads every function in the request.
            item["functions"][1]["parameters"]["properties"]["bad"] = change
            self.assertIn("JSON Schema", prepare.problem(item) or "", change)
        fine = synthetic.tool_item(4)
        fine["functions"][1]["parameters"]["properties"]["ok"] = {"type": "array", "items": {"type": "object"}}
        self.assertIsNone(prepare.problem(fine))


    def test_tool_parameters_keep_the_order_bfcl_wrote_them_in(self):
        with tempfile.TemporaryDirectory() as folder:
            prepare.write({"properties": {"zebra": 1, "apple": 2}}, folder)
            with open(os.path.join(folder, "items.json")) as f:
                self.assertEqual(list(json.load(f)["properties"]), ["zebra", "apple"])


class Requests(unittest.TestCase):
    def test_settings_per_arm(self):
        item = DATA["tasks"]["tools"]["main"][0]
        new = build_request("new", "tools", item, DATA["context"])
        self.assertEqual((new["reasoning_effort"], new["temperature"], new["tool_choice"]), ("none", 0, "auto"))
        self.assertEqual(new["tools"][0]["function"]["name"], "travel_book")
        schema = new["tools"][0]["function"]["parameters"]
        self.assertEqual((schema["type"], schema["properties"]["price"]["type"]), ("object", "number"))
        renamed = build_request("name_only", "tools", item, DATA["context"])
        self.assertEqual(renamed["max_tokens"], 512)
        self.assertFalse({"reasoning_effort", "tool_choice", "max_completion_tokens"} & renamed.keys())
        text = DATA["tasks"]["classification"]["main"][0]
        default = build_request("default", "classification", text, DATA["context"])
        self.assertFalse({"reasoning_effort", "temperature"} & default.keys())
        self.assertEqual((default["max_completion_tokens"], new["max_completion_tokens"]), (4096, 512))

    def test_every_request_pays_the_standard_price(self):
        for arm, task, item, _ in run.plan("first", DATA["tasks"]) + run.plan("name-only", DATA["tasks"])[:3]:
            self.assertEqual(build_request(arm, task, item, DATA["context"])["service_tier"], "default")

    def test_a_function_without_a_description_can_be_sent(self):
        build_request("new", "tools", tool_item("integer", [1]), DATA["context"])

    def test_arms_differ_only_in_settings(self):
        for task in ("classification", "extraction", "tools"):
            item = DATA["tasks"][task]["main"][0]
            bodies = [build_request(a, task, item, DATA["context"]) for a in ("old_a", "old_b", "new")]
            for body in bodies:
                body.pop("model")
                body.pop("reasoning_effort", None)
            self.assertTrue(bodies[0] == bodies[1] == bodies[2])


class Asking(unittest.TestCase):
    def ask(self, replies, **options):
        self.settled, self.slept = [], []
        replies = iter(replies)
        return client.ask(
            {}, lambda _: next(replies), lambda _: 1, lambda _, u: self.settled.append(u), sleep=self.slept.append, **options
        )

    def test_retries_then_succeeds(self):
        result = self.ask([(500, {"error": {}}), (0, {"error": {}}), ok()])
        self.assertEqual((result["status"], result["attempts"]), (200, 3))
        # An error is free, no reply is charged in full (None), a reply at its real size.
        self.assertEqual(self.settled, [client.NO_CHARGE, None, {"prompt_tokens": 10, "completion_tokens": 5}])

    def test_four_server_errors_are_not_an_answer(self):
        with self.assertRaises(client.Unanswered) as caught:
            self.ask([(500, {"error": {"message": "x"}})] * 4)
        self.assertEqual((caught.exception.record["answer"], caught.exception.record["attempts"]), (None, 4))

    def test_a_request_that_never_left_is_free(self):
        with self.assertRaises(client.Unanswered):
            self.ask([(0, {"error": {}, "sent": False})] * 4)
        self.assertEqual(self.settled, [client.NO_CHARGE] * 4)

    def test_a_lost_call_is_not_paid_for_twice_when_asked(self):
        with self.assertRaises(client.Unanswered):
            self.ask([(0, {"error": {}})], repeat_lost=False)
        self.assertEqual(self.settled, [None])
        self.assertEqual(self.ask([(500, {"error": {}}), ok()], repeat_lost=False)["attempts"], 2)

    def test_a_rate_limit_is_waited_out(self):
        result = self.ask([(429, {"error": {}, "retry_after": 20.0})] * 10 + [ok()])
        self.assertEqual(result["status"], 200)
        self.assertEqual(len(self.slept), 10)
        self.assertTrue(all(20 <= s <= 21 for s in self.slept))
        with self.assertRaisesRegex(client.Fatal, "rate limited"):
            self.ask([(429, {"error": {}, "retry_after": 100.0})] * 20)
        self.assertLess(sum(self.slept), client.RATE_LIMIT_PATIENCE)

    def test_a_bad_request_is_not_repeated(self):
        self.assertEqual(self.ask([(400, {"error": {"message": "no tools"}})])["attempts"], 1)

    def test_a_refused_key_or_empty_balance_stops_everything(self):
        for reply in ((401, {"error": {}}), (429, {"error": {"code": "insufficient_quota"}})):
            with self.assertRaises(client.Fatal):
                self.ask([reply])

    def test_a_malformed_reply_is_kept_and_counts_as_failed(self):
        for body in ({}, {"choices": []}, [], "text", {"model": "m", "choices": [{"message": None}]}):
            result = self.ask([(200, body)])
            self.assertEqual((result["answer"], result["reply"]), (None, body))
            self.assertEqual(self.settled, [None])

    def test_no_token_count_is_charged_in_full(self):
        for usage in (None, {}, {"prompt_tokens": 1}, {"prompt_tokens": -1, "completion_tokens": 1}):
            self.ask([(200, {**ok()[1], "usage": usage})])
            self.assertEqual(self.settled, [None])

    def test_account_names_are_taken_out_of_errors(self):
        text = "Limit for org-AbC123 and proj_x9-Y with sk-proj-abc_1, organization fine"
        result = self.ask([(400, {"error": {"message": text}})])
        self.assertEqual(result["error"], "Limit for org-... and proj_... with sk-..., organization fine")

    def test_the_whole_reply_is_kept_when_asked(self):
        self.assertEqual(self.ask([ok()], keep_reply=True)["reply"], ok()[1])
        self.assertNotIn("reply", self.ask([ok()]))


class Sending(unittest.TestCase):
    """Real HTTP against a server on this machine."""

    def answer(self, status, body, headers=()):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(status)
                for name, value in headers:
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.handle_request)
            thread.start()
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test"}):
                got = client.openai_send({"a": 1}, 5, f"http://127.0.0.1:{server.server_port}/")
            thread.join()
        return got

    def test_replies(self):
        self.assertEqual(self.answer(200, b'{"ok": 1}'), (200, {"ok": 1}))
        self.assertEqual(self.answer(200, b"<html>")[0], 0)
        self.assertEqual(self.answer(200, b'{"o', [("Content-Length", "50")])[0], 0)
        limited = self.answer(429, b'{"error": {"code": "rate"}}', [("Retry-After", "7")])
        self.assertEqual(limited, (429, {"error": {"code": "rate"}, "retry_after": 7.0}))
        self.assertEqual(self.answer(502, b"<html>")[1], {"error": {"message": "<html>"}, "retry_after": None})
        self.assertEqual(self.answer(500, b'{"error": "plain"}')[1]["error"], {"message": "plain"})


    def test_which_failures_can_have_been_charged(self):
        for cause, sent in (
            (socket.gaierror(), False),
            (ConnectionRefusedError(), False),
            (ssl.SSLCertVerificationError(), False),
            (TimeoutError(), True),
            (ConnectionResetError(), True),
        ):
            for error in (urllib.error.URLError(cause), cause):
                with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test"}):
                    with mock.patch.object(client.urllib.request, "urlopen", side_effect=error):
                        status, reply = client.openai_send({})
                self.assertEqual((status, reply["sent"]), (0, sent), error)
                self.assertEqual(reply["error"]["message"], type(cause).__name__)

    def test_no_route_is_free_only_before_the_request_is_out(self):
        for number in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN):
            cause = OSError(number, "no route")
            for error, sent in ((urllib.error.URLError(cause), False), (cause, True)):
                with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "test"}):
                    with mock.patch.object(client.urllib.request, "urlopen", side_effect=error):
                        self.assertEqual(client.openai_send({})[1]["sent"], sent)


class Money(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "spend.jsonl")

    def test_cap_survives_a_restart_and_a_lost_call(self):
        with Ledger(self.path, 1.0) as first:
            first.settle(first.reserve(0.5), 0.1)
            first.reserve(0.6)
        self.assertAlmostEqual(committed_in(self.path), 0.7)
        with Ledger(self.path, 1.0) as again:
            self.assertAlmostEqual(again.committed, 0.7)
            with self.assertRaises(OverCap):
                again.reserve(0.31)
            again.reserve(0.3)

    def test_two_runs_cannot_share_a_ledger(self):
        with Ledger(self.path, 1.0), self.assertRaises(Busy):
            Ledger(self.path, 1.0)
        Ledger(self.path, 1.0).file.close()

    def test_a_line_cut_off_mid_write_is_dropped(self):
        with Ledger(self.path, 1.0) as first:
            first.reserve(0.5)
        with open(self.path, "a") as f:
            f.write('{"event": "settle", "id": 1, "us')
        with Ledger(self.path, 1.0) as again:
            self.assertAlmostEqual(again.committed, 0.5)
            again.settle(1, 0.2)
        self.assertEqual([e["event"] for e in whole_lines(self.path)], ["reserve", "settle"])

    def test_price(self):
        self.assertAlmostEqual(list_cost("gpt-6-luna", 1_000_000, 1_000_000), 0.60)

    def test_the_cap_counts_input_at_the_dearest_price(self):
        self.assertAlmostEqual(list_cost("gpt-6-luna", 1_000_000, 0), 0.10)
        self.assertAlmostEqual(cost("gpt-6-luna", 1_000_000, 0), 0.125)
        for model in ("gpt-4o-mini-2024-07-18", "gpt-4.1-mini-2025-04-14"):
            self.assertEqual(cost(model, 1000, 10), list_cost(model, 1000, 10))

    def test_the_bill_follows_the_cache_counts(self):
        details = {"cached_tokens": 200_000, "cache_write_tokens": 300_000}
        usage = {"prompt_tokens": 1_000_000, "completion_tokens": 100_000, "prompt_tokens_details": details}
        self.assertAlmostEqual(billed("gpt-6-luna", usage), 0.5 * 0.10 + 0.2 * 0.01 + 0.3 * 0.125 + 0.1 * 0.50)
        self.assertAlmostEqual(billed("gpt-4o-mini-2024-07-18", usage), 0.8 * 0.15 + 0.2 * 0.075 + 0.1 * 0.60)
        for none in ({}, {"prompt_tokens_details": None}, {"prompt_tokens_details": {"cached_tokens": None}}):
            plain = {"prompt_tokens": 1000, "completion_tokens": 10, **none}
            self.assertAlmostEqual(billed("gpt-6-luna", plain), list_cost("gpt-6-luna", 1000, 10))

    def test_no_bill_is_above_the_cap_price(self):
        for model in ("gpt-4o-mini-2024-07-18", "gpt-4.1-mini-2025-04-14", "gpt-6-luna"):
            self.assertIn(model, PRICES)
            self.assertIn(model, CACHE_PRICES)
            for cached, written in ((0, 0), (1000, 0), (0, 1000), (400, 600)):
                details = {"cached_tokens": cached, "cache_write_tokens": written}
                usage = {"prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": details}
                self.assertLessEqual(billed(model, usage), cost(model, 1000, 10) + 1e-12)


class Running(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out, self.items = os.path.join(folder.name, "results"), os.path.join(folder.name, "items.json")
        self.spend = os.path.join(self.out, "spend-stub.jsonl")
        with open(self.items, "w") as f:
            json.dump(DATA, f)

    def go(self, phase, **options):
        return quiet(run.run, phase, self.items, self.out, True, **options)

    def live(self, phase, send, **options):
        """The path a real run takes, with `send` in place of OpenAI."""
        return quiet(run.run, phase, self.items, self.out, False, send=send, spend=self.out + "-spend.jsonl", **options)

    def stored(self, phase):
        return whole_lines(os.path.join(self.out, run.results_file(phase)))

    def test_whole_run_and_no_early_look(self):
        self.go("first")
        self.go("pilot")
        self.assertIn("PROJECTED MAIN RUN", quiet(report.projection, self.items, self.out))
        self.go("name-only")
        self.assertIn("status 200", quiet(report.name_only, self.items, self.out))
        self.go("main")
        text = quiet(report.main_report, self.items, self.out)
        self.assertIn("STUB RUN", text)
        self.assertEqual(text.count("| gpt-4"), 6)
        path = os.path.join(self.out, "main.jsonl")
        with open(path) as f:
            lines = f.readlines()
        self.assertEqual(len(lines), len(run.plan("main", DATA["tasks"])))
        with open(path, "w") as f:
            f.writelines(lines[:-1])
        with self.assertRaisesRegex(SystemExit, "1 planned replies"):
            quiet(report.main_report, self.items, self.out)
        before = os.path.getsize(self.spend)
        self.go("main")
        self.assertLess(os.path.getsize(self.spend) - before, 200)

    def test_the_cap_stops_the_run_and_covers_a_second_folder(self):
        def uncounted(_):
            return 200, {**ok()[1], "usage": None}

        with self.assertRaisesRegex(run.Stopped, "cap"):
            self.live("pilot", uncounted, cap=0.02)
        spend = self.out + "-spend.jsonl"
        self.assertLessEqual(committed_in(spend), 0.02)
        with self.assertRaisesRegex(run.Stopped, "cap"):
            quiet(run.run, "pilot", self.items, self.out + "-second", False, send=uncounted, spend=spend, cap=0.0201)
        self.assertLessEqual(committed_in(spend), 0.0201)

    def test_an_outage_stores_nothing_and_a_later_run_finishes(self):
        with mock.patch.object(client, "RETRIES", 0):
            with self.assertRaisesRegex(run.Stopped, "10 calls in a row"):
                self.live("pilot", lambda _: (503, {"error": {}}))
            self.assertEqual(self.stored("pilot"), [])
            self.live("first", lambda _: ok())
            self.assertEqual(len(self.stored("first")), len(run.plan("first", DATA["tasks"])))

    def give_up(self, phase):
        """Nothing may be sent, whatever the date."""

        class Later(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2027, 1, 3, tzinfo=tz)

        with mock.patch.object(run.datetime, "datetime", Later):
            return self.live(phase, mock.Mock(side_effect=AssertionError), give_up=True)

    def test_a_lost_call_is_stored_as_failed_only_after_three_runs_an_hour_apart(self):
        planned, clock = len(run.plan("first", DATA["tasks"])), [0]
        bodies = [json.dumps(build_request(a, t, i, DATA["context"])) for a, t, i, _ in run.plan("first", DATA["tasks"])]

        def send(body):
            return (500, {"error": {}}) if json.dumps(body) == bodies[4] else ok()

        fake = mock.Mock(wraps=time, time=lambda: clock[0])
        with mock.patch.object(client, "RETRIES", 0), mock.patch.object(run, "time", fake):
            for at, runs_so_far in ((0, 1), (60, 1), (3600, 2), (7200, 3)):
                clock[0] = at
                with self.assertRaisesRegex(run.Stopped, "1 calls got no reply"):
                    self.live("first", send)
                self.assertEqual(len(self.stored("first")), planned - 1)
                if runs_so_far < 3:
                    with self.assertRaisesRegex(run.Stopped, "1 calls have no reply"):
                        self.give_up("first")
                    self.assertEqual(len(self.stored("first")), planned - 1)
        self.give_up("first")
        rows = self.stored("first")
        self.assertEqual((len(rows), sum(r["answer"] is None for r in rows)), (planned, 1))
        self.live("first", mock.Mock(side_effect=AssertionError))

    def test_an_outage_never_counts_against_a_call(self):
        with mock.patch.object(client, "RETRIES", 0):
            for hour in range(4):
                fake = mock.Mock(wraps=time, time=lambda hour=hour: 3600 * hour)
                with mock.patch.object(run, "time", fake), self.assertRaisesRegex(run.Stopped, "in a row"):
                    # One at a time, so nothing else is on its way when the run stops.
                    self.live("pilot", lambda _: (503, {"error": {}}), workers=1)
        planned = len(run.plan("pilot", DATA["tasks"]))
        with self.assertRaisesRegex(run.Stopped, f"{planned} calls have no reply"):
            self.give_up("pilot")
        self.assertEqual(self.stored("pilot"), [])

    def unanswered(self, phase):
        return whole_lines(os.path.join(self.out, run.unanswered_file(phase)))

    def test_a_late_reply_after_an_outage_does_not_count_the_outage(self):
        failed, lock, outage = [], threading.Lock(), threading.Event()

        def send(_):
            with lock:
                first = not failed
                failed.append(1)
                if len(failed) == run.OUTAGE + 1:
                    threading.Timer(0.3, outage.set).start()
            if first:
                outage.wait(10)
                return ok()
            return 503, {"error": {}}

        with mock.patch.object(client, "RETRIES", 0), self.assertRaisesRegex(run.Stopped, "in a row"):
            self.live("pilot", send, workers=2)
        self.assertEqual((len(self.stored("pilot")), self.unanswered("pilot")), (1, []))

    def test_an_answer_ends_the_row(self):
        count = []

        def send(_):
            count.append(1)
            return ok() if len(count) % 5 == 0 else (503, {"error": {}})

        planned = len(run.plan("first", DATA["tasks"]))
        with mock.patch.object(client, "RETRIES", 0), self.assertRaisesRegex(run.Stopped, "calls got no reply"):
            self.live("first", send, workers=1)
        self.assertEqual(len(self.stored("first")), planned // 5)
        self.assertEqual(len(self.unanswered("first")), planned - planned // 5)

    def test_calls_still_on_their_way_in_an_outage_are_not_counted(self):
        sent, lock, everyone, others_done = [], threading.Lock(), threading.Event(), threading.Event()

        def send(_):
            with lock:
                sent.append(1)
                number = len(sent)
                if number == 16:
                    everyone.set()
            everyone.wait(10)
            if number == 1:
                others_done.wait(10)
                return ok()
            if number == 16:
                threading.Timer(0.5, others_done.set).start()
            return 503, {"error": {}}

        with mock.patch.object(client, "RETRIES", 0), self.assertRaisesRegex(run.Stopped, "in a row"):
            self.live("pilot", send, workers=16)
        self.assertEqual((len(self.stored("pilot")), self.unanswered("pilot")), (1, []))

    def test_being_offline_is_never_a_wrong_answer(self):
        plan = run.plan("first", DATA["tasks"])
        last = {json.dumps(build_request(a, t, i, DATA["context"])) for a, t, i, _ in plan[-5:]}

        def send(body):
            return (0, {"error": {"message": "gaierror"}, "sent": False}) if json.dumps(body) in last else ok()

        with mock.patch.object(client, "RETRIES", 0):
            for hour in range(4):
                fake = mock.Mock(wraps=time, time=lambda hour=hour: 3600 * hour)
                with mock.patch.object(run, "time", fake), self.assertRaisesRegex(run.Stopped, "5 calls got no reply"):
                    self.live("first", send)
        self.assertEqual(self.unanswered("first"), [])
        with self.assertRaisesRegex(run.Stopped, "5 calls have no reply"):
            self.give_up("first")
        self.assertEqual(len(self.stored("first")), len(plan) - 5)

    def test_control_c_stops_when_nobody_reads_the_output(self):
        class Gone(io.StringIO):
            def write(self, _):
                raise BrokenPipeError

        sent, lock = [], threading.Lock()

        def send(_):
            with lock:
                sent.append(1)
                last = len(sent) == 16
            if last:
                os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.05)
            return ok()

        with contextlib.redirect_stdout(Gone()), self.assertRaisesRegex(run.Stopped, "interrupted"):
            run.run("pilot", self.items, self.out, False, send=send, spend=self.out + "-spend.jsonl")
        self.assertLess(len(sent), 100)
        self.assertEqual(len(self.stored("pilot")), len(sent))

    def test_a_run_that_goes_past_the_deadline_stops(self):
        sent, seconds = [], datetime.datetime(2027, 1, 2, 23, 59, tzinfo=datetime.timezone.utc).timestamp()

        class Clock(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls.fromtimestamp(seconds + 10 * len(sent), tz)

        def send(_):
            sent.append(1)
            # The last one before midnight fails, and its second attempt would be too late.
            return (503, {"error": {}}) if len(sent) == 6 else ok()

        fake = mock.Mock(wraps=time, time=lambda: seconds + 10 * len(sent))
        with mock.patch.object(run.datetime, "datetime", Clock), mock.patch.object(run, "time", fake):
            with self.assertRaisesRegex(run.Stopped, "last day"):
                self.live("first", send, workers=1)
        self.assertEqual(len(sent), 6)
        self.assertEqual([r["at"] for r in self.stored("first")], [seconds + 10 * n for n in range(5)])

    def test_a_run_stopped_for_another_reason_does_not_count_its_last_calls(self):
        replies = iter([(503, {"error": {}})] * 3 + [(401, {"error": {}})])
        with mock.patch.object(client, "RETRIES", 0), self.assertRaisesRegex(run.Stopped, "401"):
            self.live("first", lambda _: next(replies), workers=1)
        self.assertEqual(self.unanswered("first"), [])

    def test_control_c_twice_keeps_every_reply_that_was_paid_for(self):
        sent, lock, release = [], threading.Lock(), threading.Event()

        def send(_):
            with lock:
                sent.append(1)
                last = len(sent) == 16
            if last:
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.2)
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.2)
                release.set()
            release.wait(10)
            return ok()

        before = signal.getsignal(signal.SIGINT)
        with self.assertRaisesRegex(run.Stopped, "interrupted"):
            self.live("pilot", send)
        self.assertEqual(len(self.stored("pilot")), len(sent))
        self.assertLess(len(sent), 40)
        self.assertIs(signal.getsignal(signal.SIGINT), before)
        self.live("pilot", lambda _: ok())
        rows = self.stored("pilot")
        self.assertEqual(len(rows), len({run.key(r["arm"], r["task"], r["item"], r["repeat"]) for r in rows}))
        self.assertEqual(len(rows), len(run.plan("pilot", DATA["tasks"])))

    def test_a_torn_last_reply_is_asked_again(self):
        self.go("first")
        path = os.path.join(self.out, "pilot.jsonl")
        with open(path, "rb+") as f:
            f.truncate(os.path.getsize(path) - 10)
        self.go("first")
        self.assertEqual(len(self.stored("first")), len(run.plan("first", DATA["tasks"])))

    def test_no_calls_after_the_deadline(self):
        class Later(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2027, 1, 3, tzinfo=tz)

        with mock.patch.object(run.datetime, "datetime", Later), self.assertRaisesRegex(run.Stopped, "last day"):
            self.live("first", lambda _: ok())

    def test_the_name_only_check_comes_before_the_main_run(self):
        with self.assertRaisesRegex(run.Stopped, "name-only"):
            self.go("main")
        self.assertEqual(self.stored("main"), [])

    def test_the_pilot_comes_before_the_main_run(self):
        self.go("name-only")
        self.go("first")
        with self.assertRaisesRegex(run.Stopped, "the pilot is not finished"):
            self.go("main")
        self.go("pilot")
        path = os.path.join(self.out, "pilot.run.json")
        with open(path) as f:
            stored = json.load(f)
        with open(path, "w") as f:
            json.dump({**stored, "stub": False}, f)
        with self.assertRaisesRegex(run.Stopped, "the pilot was a stub run"):
            self.go("main")
        self.assertEqual(self.stored("main"), [])

    def test_giving_up_needs_no_key(self):
        self.go("first")
        folder = os.path.join(os.path.dirname(self.items), "copy")  # the real folder holds the real ledger
        shutil.copytree(os.path.dirname(HERE), folder, ignore=shutil.ignore_patterns("data", "dry", "results", "spend.jsonl"))
        environment = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
        command = [sys.executable, "-B", "run.py", "first", "--items", self.items, "--out", self.out]
        for options, message in (([], "OPENAI_API_KEY"), (["--give-up"], "changed since")):
            done = subprocess.run([*command, *options], cwd=folder, env=environment, capture_output=True, text=True)
            self.assertIn(message, done.stderr)

    def test_a_stub_or_outdated_name_only_check_does_not_open_the_main_run(self):
        self.go("name-only")
        with self.assertRaisesRegex(run.Stopped, "stub run"):
            self.live("main", mock.Mock(side_effect=AssertionError))
        with open(self.items, "a") as f:
            f.write("\n")
        with self.assertRaisesRegex(run.Stopped, "other code or items"):
            self.go("main")
        self.assertFalse(os.path.exists(os.path.join(self.out, "main.run.json")))

    def test_changed_code_or_items_stops_a_resume(self):
        self.go("first")
        with open(self.items, "a") as f:
            f.write("\n")
        with self.assertRaisesRegex(run.Stopped, "changed"):
            self.go("pilot")

    def test_a_changed_model_or_a_broken_arm_stops(self):
        good = {"answer": {}, "model": "a"}
        guard = run.Guard([{"arm": "new", **good}])
        with self.assertRaisesRegex(run.Stopped, "then b"):
            guard.see({"arm": "new", **good, "model": "b"})
        failed = {"arm": "old_a", "answer": None}
        run.Guard([{"arm": "old_a", **good}] * 196 + [failed] * 4)
        with self.assertRaisesRegex(run.Stopped, "failed"):
            run.Guard([{"arm": "old_a", **good}] * 195 + [failed] * 5)
        run.Guard([{**failed, "arm": "name_only"}] * 300)

    def test_order_mixes_arms_and_plans_each_call_once(self):
        calls = run.plan("main", DATA["tasks"])
        self.assertEqual(len({run.key(a, t, i["id"], r) for a, t, i, r in calls}), len(calls))
        self.assertGreater(len({c[0] for c in calls[:12]}), 2)


class Reporting(unittest.TestCase):
    """A main run whose result is known, because the test decides who gets what right."""

    # By position in the main items. Old A misses 5, old B none. New misses 40 others.
    WRONG = {"old_a": range(5), "old_b": (), "new": range(5, 45), "default": ()}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out, self.items = folder.name, os.path.join(folder.name, "items.json")
        with open(self.items, "w") as f:
            json.dump(DATA, f)
        with open(os.path.join(self.out, "main.run.json"), "w") as f:
            json.dump(run.fingerprint(self.items, False), f)

    def write(self, change=lambda row, position: row):
        with open(os.path.join(self.out, "main.jsonl"), "w") as f:
            for arm, task, item, repeat in run.plan("main", DATA["tasks"]):
                position = DATA["tasks"][task]["main"].index(item)
                right = run.right_answer(task, item)
                chance = 0 if position in self.WRONG[arm] else 1
                body = {"model": "m"}
                row = client.ask(body, client.stub_send(right, chance, 0), lambda _: 1, lambda *_: None)
                row = {"arm": arm, "task": task, "item": item["id"], "repeat": repeat, **row}
                f.write(json.dumps(change(row, position)) + "\n")

    def text(self):
        return quiet(report.main_report, self.items, self.out)

    def test_a_worse_new_model_reads_as_worse(self):
        self.write()
        text = self.text()
        self.assertEqual(len(DATA["tasks"]["classification"]["main"]), 200)
        # Old A right on 195 of 200, new on 160: (5 - 40) / 200 = -17.5 points.
        self.assertIn("| gpt-4o-mini-2024-07-18 | classification | 200 | 97.5% | 80.0% | -17.5 |", text)
        self.assertIn("| gpt-4.1-mini-2025-04-14 | tools | 200 | 100.0% | 80.0% | -20.0 |", text)
        self.assertEqual(text.count("| worse by more than 3 |"), 6)
        self.assertIn("do not change any verdict", text)
        with open(os.path.join(self.out, "differences.jsonl")) as f:
            self.assertEqual(sum(json.loads(line)["task"] == "tools" for line in f), 45)

    def test_noise_counts_items_that_change_between_answers(self):
        flips = set(DATA["tasks"]["tools"]["repeated"][:7])

        def change(row, _):
            if row["arm"] == "old_b" and row["item"] in flips and row["repeat"] == 3 and row["task"] == "tools":
                row["answer"] = {"text": "", "calls": []}
            return row

        self.write(change)
        repeated = len(DATA["tasks"]["tools"]["repeated"])
        self.assertRegex(self.text(), rf"old_b\s+tools\s+pass or fail changed between answers on 7 of {repeated}\n")

    def test_a_request_refused_for_every_model_is_left_out_and_listed(self):
        def change(row, position):
            if row["task"] == "tools" and position == 100:
                row = {**row, "status": 400, "answer": None, "error": "bad", "usage": None}
                del row["model"], row["finish_reason"]
            return row

        self.write(change)
        text = self.text()
        self.assertIn("| tools | 199 |", text)
        self.assertIn(f"tools ['{DATA['tasks']['tools']['main'][100]['id']}']", text)

    def test_failed_calls_that_change_a_verdict_are_shown(self):
        def change(row, position):
            if row["arm"] == "new" and 5 <= position < 45:
                row["answer"] = None
            return row

        self.write(change)
        self.assertIn("change a verdict:", self.text())

    def test_another_scorer_than_the_one_in_the_run_is_refused(self):
        self.write()
        path = os.path.join(self.out, "main.run.json")
        with open(path) as f:
            stored = json.load(f)
        stored["sha256"]["scorers.py"] = "other"
        with open(path, "w") as f:
            json.dump(stored, f)
        with self.assertRaisesRegex(SystemExit, "scorers.py"):
            self.text()


class Baseline(unittest.TestCase):
    BODY = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source, self.out = os.path.join(folder.name, "in.jsonl"), os.path.join(folder.name, "out.jsonl")

    def save(self, bodies, replies, cap=1.0):
        with open(self.source, "w") as f:
            f.writelines(json.dumps(b) + "\n" for b in bodies)
        replies = iter(replies)
        return quiet(save_baseline.save, self.source, self.out, cap, lambda _: next(replies))

    def test_saves_the_whole_reply_once_and_retries_failures(self):
        text = self.save([self.BODY] * 2, [ok(), (400, {"error": {"message": "bad"}})])
        self.assertIn("1 of 2 replies saved", text)
        self.save([self.BODY] * 2, [ok()])
        rows = whole_lines(self.out)
        self.assertEqual([r["line"] for r in rows], [1, 2])
        self.assertEqual((rows[0]["reply"], rows[0]["request"]), (ok()[1], self.BODY))
        self.save([self.BODY] * 2, [])

    def test_a_reply_in_an_unknown_shape_was_paid_for_and_is_saved(self):
        custom = {"id": "c", "type": "custom", "custom": {"name": "sql", "input": "select 1"}}
        reply = ok()[1]
        reply["choices"][0]["message"] = {"content": None, "tool_calls": [custom]}
        self.assertIn("1 of 1 replies saved", self.save([self.BODY], [(200, reply)]))
        self.assertEqual(whole_lines(self.out)[0]["reply"], reply)

    def test_without_a_connection_it_stops_and_spends_nothing(self):
        with mock.patch.object(client, "RETRIES", 0), self.assertRaisesRegex(client.Fatal, "3 requests in a row"):
            self.save([self.BODY] * 5, [(0, {"error": {"message": "gaierror"}, "sent": False})] * 3)
        self.assertEqual(committed_in(self.out + ".spend"), 0)

    def test_a_slow_reply_is_waited_for_and_never_bought_twice(self):
        self.assertEqual(save_baseline.SEND.keywords, {"timeout": 900})
        text = self.save([self.BODY] * 2, [(0, {"error": {"message": "TimeoutError"}}), ok()])
        self.assertIn("1 of 2 replies saved", text)

    def test_it_pays_the_standard_price_and_saves_your_own_request(self):
        seen = []

        def send(body):
            seen.append(body)
            return ok()

        with open(self.source, "w") as f:
            f.write(json.dumps(self.BODY) + "\n")
        quiet(save_baseline.save, self.source, self.out, 1.0, send)
        self.assertEqual(seen, [{**self.BODY, "service_tier": "default"}])
        self.assertEqual(whole_lines(self.out)[0]["request"], self.BODY)

    def test_the_cap_is_checked_before_sending(self):
        with self.assertRaises(OverCap):
            self.save([self.BODY], [], cap=0.000001)

    def test_a_cut_off_emoji_does_not_stop_the_rest(self):
        odd = {**self.BODY, "messages": [{"role": "user", "content": "\ud83d"}]}
        self.assertIn("2 of 2 replies saved", self.save([odd, self.BODY], [ok(), ok()]))

    def test_a_changed_request_is_not_mixed_in(self):
        self.save([self.BODY], [ok()])
        with self.assertRaisesRegex(SystemExit, "line 1"):
            self.save([{**self.BODY, "max_tokens": 6}], [])

    def test_requests_the_cap_cannot_cover_are_refused(self):
        image = [{"role": "user", "content": [{"type": "image_url"}]}]
        for change, reason in (
            ({"model": "ft:x"}, "--price"),
            ({"max_tokens": None}, "max_completion_tokens"),
            ({"stream": True}, "stream"),
            ({"n": 2}, "stream and n"),
            ({"service_tier": "priority"}, "service_tier"),
            ({"web_search_options": {}}, "web_search_options"),
            ({"messages": image}, "image"),
        ):
            with self.assertRaisesRegex(SystemExit, reason):
                self.save([{**self.BODY, **change}], [])


if __name__ == "__main__":
    unittest.main()
