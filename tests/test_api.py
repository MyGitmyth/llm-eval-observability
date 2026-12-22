import os,unittest
from pathlib import Path
from unittest.mock import patch
try:
    from fastapi.testclient import TestClient
    from llm_eval.api import app,cases
    HAS_API=True
except ImportError:HAS_API=False
from llm_eval.harness import load_cases
@unittest.skipUnless(HAS_API,"API extra not installed")
class APITests(unittest.TestCase):
    def test_dashboard_and_results(self):
        with TestClient(app) as c:
            self.assertIn("Evidence evaluation workbench",c.get("/").text)
            result=c.post("/evaluate",json={}).json()
            self.assertEqual(result["candidate"]["metrics"]["accuracy"],.8)
            self.assertEqual(result["baseline"]["metrics"]["accuracy"],.4)
            self.assertTrue(result["gate"]["passed"])
            self.assertEqual(cases(),load_cases(Path(__file__).resolve().parents[1]/"evaluation/questions.json"))
    def test_model_disabled(self):
        with patch.dict(os.environ,{"ENABLE_OLLAMA":"0"}),TestClient(app) as c:
            self.assertEqual(c.post("/evaluate",json={"candidate":"ollama"}).status_code,503)
