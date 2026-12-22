import argparse,json
from pathlib import Path
from .harness import *
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True)
    e=sub.add_parser("evaluate");e.add_argument("dataset",type=Path);e.add_argument("--adapter",choices=["first","lexical","ollama"],default="lexical");e.add_argument("--model",default="qwen3:4b");e.add_argument("--out",type=Path)
    g=sub.add_parser("gate");g.add_argument("baseline",type=Path);g.add_argument("candidate",type=Path);g.add_argument("--max-drop",type=float,default=.05)
    a=p.parse_args()
    if a.command=="evaluate":
        result=evaluate(load_cases(a.dataset),{"first":FirstEvidence,"lexical":LexicalEvidence,"ollama":lambda:Ollama(a.model)}[a.adapter]())
        output=json.dumps(result,indent=2)
        if a.out:a.out.write_text(output+"\n")
        print(output)
    else:
        if not 0<=a.max_drop<=1:p.error("max-drop must be 0–1")
        result=regression(json.loads(a.baseline.read_text()),json.loads(a.candidate.read_text()),a.max_drop)
        print(json.dumps(result,indent=2));raise SystemExit(0 if result["passed"] else 1)
if __name__=="__main__":main()
