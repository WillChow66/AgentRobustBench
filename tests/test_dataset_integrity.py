"""Static checks on the released evaluation data."""

import json
from pathlib import Path
import unittest

DATA_DIR = Path(__file__).resolve().parents[1] / "hf_data" / "datasets" / "api_eval"


class PromptIntegrityTests(unittest.TestCase):
    def test_no_conversation_ends_with_an_assistant_turn(self):
        # A trailing assistant turn is sent to the model as part of the prompt,
        # so it must never carry the reference answer.
        files = sorted(DATA_DIR.glob("*.jsonl"))
        self.assertEqual(len(files), 17)
        for path in files:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line)
                    conversation = json.loads(record["conversation"])
                    with self.subTest(file=path.name, id=record["id"]):
                        self.assertNotEqual(conversation[-1]["role"], "assistant")


if __name__ == "__main__":
    unittest.main()
