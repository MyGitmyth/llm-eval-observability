import json
from pathlib import Path
from llm_eval.harness import *
cases=load_cases(Path(__file__).with_name("questions.json"))
a,b=evaluate(cases,FirstEvidence()),evaluate(cases,LexicalEvidence())
report={"baseline":a,"candidate":b,"gate":regression(a,b)}
print(json.dumps(report,indent=2))
assert report["gate"]["passed"]
