import unittest
from pathlib import Path
from llm_eval.harness import *
CASES=Path(__file__).resolve().parents[1]/"evaluation/questions.json"
class Broken:
    name="broken"
    def answer(self,case):raise RuntimeError("failure")
class Tests(unittest.TestCase):
    def setUp(self):self.cases=load_cases(CASES)
    def test_dataset(self):self.assertEqual(len(self.cases),10)
    def test_quote_source(self):
        c=self.cases[0];self.assertTrue(score(c,Response(c.evidence["leave"],[{"source":"leave","quote":c.evidence["leave"]}]))["correct"])
    def test_fabricated_citation(self):
        c=self.cases[0];self.assertFalse(score(c,Response("18 annual leave days",[{"source":"fake","quote":"18 annual leave days"}]))["correct"])
    def test_wrong_quote(self):
        c=self.cases[0];self.assertEqual(score(c,Response("18 annual leave days",[{"source":"leave","quote":"99 days"}]))["valid_citations"],0)
    def test_abstain(self):self.assertTrue(score(self.cases[-1],Response(None,[]))["correct"])
    def test_false_evidence(self):self.assertFalse(score(self.cases[8],LexicalEvidence().answer(self.cases[8]))["correct"])
    def test_error_not_abstention(self):
        r=evaluate(self.cases,Broken());self.assertEqual(r["metrics"]["errors"],10);self.assertEqual(r["metrics"]["accuracy"],0)
    def test_hash_reproducible(self):self.assertEqual(evaluate(self.cases,FirstEvidence())["dataset_sha256"],evaluate(self.cases,LexicalEvidence())["dataset_sha256"])
    def test_gate(self):
        a,b=evaluate(self.cases,FirstEvidence()),evaluate(self.cases,LexicalEvidence());self.assertTrue(regression(a,b)["passed"]);self.assertFalse(regression(b,a)["passed"])
    def test_gate_mismatched(self):
        a,b=evaluate(self.cases,FirstEvidence()),evaluate(self.cases[:2],FirstEvidence())
        with self.assertRaises(ValueError):regression(a,b)
    def test_latency_percentile(self):self.assertEqual(percentile([1,2,3,4,5],.95),5)
    def test_trace_count(self):self.assertEqual(len(evaluate(self.cases,LexicalEvidence())["traces"]),10)
if __name__=="__main__":unittest.main()
