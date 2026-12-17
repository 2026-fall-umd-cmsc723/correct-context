import contextlib
import io
from argparse import Namespace
import unittest

import oracle


class TextTokenizer:
    eos_token = "<eos>"

    def __init__(self, text):
        self.text = text

    def decode(self, ids, *, skip_special_tokens):
        return self.text


class OracleTests(unittest.TestCase):
    def test_prefix_cuts_and_continuation_budget(self):
        spec = {"cue_ids": {"b": [20, 21], "c": [30]}, "context": 8}
        case = {"doc_id": 1, "prompt_ids": [99], "original_ids": [1, 2, 3, 4, 5], "start": 1, "end": 3}
        self.assertEqual(oracle.prefix_for(spec, case, "unedited"), [1, 2, 3])
        self.assertEqual(oracle.prefix_for(spec, case, "keep_reconsider"), [1, 2, 3, 20, 21])
        self.assertEqual(oracle.prefix_for(spec, case, "keep_check"), [1, 2, 3, 30])
        self.assertEqual(oracle.prefix_for(spec, case, "delete"), [1])
        self.assertEqual(oracle.prefix_for(spec, case, "reconsider"), [1, 20, 21])
        self.assertEqual(oracle.prefix_for(spec, case, "check"), [1, 30])
        self.assertEqual(oracle.budget_for(spec, case), 2)

    def test_gsm8k_decoder_ignores_thinking_and_trailing_eos_text(self):
        tok = TextTokenizer("227 </think> 45 </think> The answer is $1,234.<eos> 0")
        self.assertEqual(oracle.score(tok, True, [], "1234"), (True, "$1,234."))
        unclosed = TextTokenizer("Step 1. The answer is 42.")
        self.assertEqual(oracle.score(unclosed, True, [], "42"), (False, "[invalid]"))
        self.assertEqual(oracle.score(unclosed, False, [], "42"), (True, "42."))

    def test_rejects_duplicate_and_unpaired_outcomes(self):
        spec, cases = oracle.load_cases("qwen25")
        case = cases[0]
        outcomes = oracle.published_outcomes("qwen25", spec)
        outcome = next(r for r in outcomes if r["doc_id"] == case["doc_id"] and r["arm"] == "unedited")
        oracle.validate_outcomes(spec, [case], [outcome], ["unedited"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            oracle.validate_outcomes(spec, [case], [outcome, outcome], ["unedited"])
        with self.assertRaisesRegex(ValueError, "decoding metadata"):
            oracle.validate_outcomes(spec, [case], [dict(outcome, seed=outcome["seed"] + 1)], ["unedited"])

    def test_archived_table(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            oracle.table(Namespace(results=None, latex=False))
        self.assertEqual(stream.getvalue().splitlines()[2:], [
            "| Keep, resample | 99.8% | 96.7% |",
            "| Keep + phrase (b) | 88.4% | 85.1% |",
            "| Keep + phrase (c) | 92.8% | 83.2% |",
            "| Delete only | 99.4% | 90.2% |",
            "| Delete + phrase (b) | 83.2% | 75.7% |",
            "| Delete + phrase (c) | 87.0% | 77.2% |",
        ])
        tex = oracle.latex_table([500, 500], {"Delete only": ["99.4%", "90.2%"]})
        self.assertIn(r"Delete only & 99.4\% & 90.2\% \\", tex)


if __name__ == "__main__":
    unittest.main()
