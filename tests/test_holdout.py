from pathlib import Path
import unittest
from llm_eval.harness import load_cases,evaluate,LexicalEvidence
class HoldoutTests(unittest.TestCase):
    def test_balanced_and_disjoint(self):
        root=Path(__file__).parents[1]/"evaluation"
        cases=load_cases(root/"holdout.json")
        old=load_cases(root/"questions.json")
        self.assertEqual(len(cases),50)
        self.assertEqual(sum(x.expected_source is not None for x in cases),25)
        self.assertFalse({x.question for x in cases}&{x.question for x in old})
        self.assertEqual(evaluate(cases,LexicalEvidence())["metrics"]["errors"],0)
