"""Versioned, separate synthetic evaluation split (not used for adapter tuning)."""
from pathlib import Path
import argparse,json
from llm_eval.harness import load_cases,evaluate,regression,FirstEvidence,LexicalEvidence,Ollama

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--out",type=Path,default=Path("evaluation/holdout_results.json"))
    args=parser.parse_args()
    cases=load_cases(Path(__file__).with_name("holdout.json"))
    baseline=evaluate(cases,FirstEvidence())
    lexical=evaluate(cases,LexicalEvidence())
    results={"baseline":baseline,"lexical":lexical,"lexical_gate":regression(baseline,lexical)}
    if args.model:
        candidate=evaluate(cases,Ollama(args.model))
        results["model"]=candidate
        results["model_vs_lexical"]=regression(lexical,candidate)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(results,indent=2)+"\n")
    for key,value in results.items():
        print(key, json.dumps(value.get("metrics",value)),flush=True)
if __name__=="__main__":main()
