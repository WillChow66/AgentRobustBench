"""Request fields sent by scripts/run_eval.py."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_eval  # noqa: E402

DATA_DIR = ROOT / "hf_data" / "datasets" / "api_eval"
NO_THINKING = {"thinking": {"type": "disabled"}}


class FakeClient:
    """Records chat.completions.create kwargs and returns a fixed reply."""

    def __init__(self, reply="reply"):
        self.calls = []
        self.reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.reply, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _sample():
    return run_eval.load_samples(DATA_DIR / "clean.jsonl")[0]


class RequestExtraBodyTest(unittest.TestCase):
    def test_no_options_sends_no_extra_body(self):
        client = FakeClient()
        run_eval.run_single_pass(_sample(), client, "m", 0.001, 1024, False)
        self.assertNotIn("extra_body", client.calls[0])

    def test_enable_thinking_unchanged(self):
        client = FakeClient()
        run_eval.run_single_pass(_sample(), client, "m", 0.001, 1024, False,
                                 enable_thinking=False)
        self.assertEqual(client.calls[0]["extra_body"],
                         {"chat_template_kwargs": {"enable_thinking": False}})

    def test_extra_body_single_pass(self):
        client = FakeClient()
        run_eval.run_single_pass(_sample(), client, "m", 0.001, 1024, False,
                                 extra_body=NO_THINKING)
        call = client.calls[0]
        self.assertEqual(call["extra_body"], NO_THINKING)
        self.assertEqual(call["temperature"], 0.001)
        self.assertEqual(call["max_tokens"], 1024)

    def test_extra_body_merged_after_enable_thinking(self):
        client = FakeClient()
        run_eval.run_single_pass(_sample(), client, "m", 0.001, 1024, False,
                                 enable_thinking=False, extra_body=NO_THINKING)
        self.assertEqual(client.calls[0]["extra_body"], {
            "chat_template_kwargs": {"enable_thinking": False},
            "thinking": {"type": "disabled"},
        })

    def test_extra_body_both_transition_passes(self):
        client = FakeClient()
        with patch.object(run_eval, "parse_tool_calls",
                          return_value=[{"name": "tool", "parameters": {}}]):
            run_eval.run_transition_pass(_sample(), client, "m", 0.001, 1024, False,
                                         error_message="timeout",
                                         extra_body=NO_THINKING)
        self.assertEqual(len(client.calls), 2)
        for call in client.calls:
            self.assertEqual(call["extra_body"], NO_THINKING)

    def test_json_object_argument(self):
        self.assertEqual(run_eval._json_object('{"thinking": {"type": "disabled"}}'),
                         NO_THINKING)
        for bad in ("[1]", "not json"):
            with self.assertRaises(argparse.ArgumentTypeError):
                run_eval._json_object(bad)


if __name__ == "__main__":
    unittest.main()
