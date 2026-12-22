"""Execute real local Ollama calls; never substitute a mock or call errors abstentions."""
import argparse,json,sys,subprocess
from pathlib import Path
from dataclasses import asdict
from time import perf_counter
from urllib.request import urlopen
from urllib.error import URLError
from tempfile import TemporaryDirectory

def run(repo_root:Path,model:str,out:Path):
    try:
        with urlopen("http://127.0.0.1:11434/api/tags",timeout=5) as r:tags=json.load(r)["models"]
        installed={x["name"]:x for x in tags}
        digest=installed[model]["digest"]
        with urlopen("http://127.0.0.1:11434/api/version",timeout=5) as r:version=json.load(r)["version"]
    except (OSError,ValueError,KeyError,TypeError) as e:
        print("LIVE TEST NOT RUN: Ollama or requested model is unavailable ("+type(e).__name__+").",file=sys.stderr)
        return 2
    for repo in ("enterprise-rag-platform","agentic-enterprise-assistant","conversational-data-analyst","llm-eval-observability"):
        sys.path.insert(0,str(repo_root/repo/"src"))
    from enterprise_rag.ingest import load_corpus
    from enterprise_rag.retrieval import Index
    from enterprise_rag.answer import answer_question
    from enterprise_rag.ollama import Ollama as RagModel
    from agentic_assistant.model import OllamaRouter
    from data_analyst.analytics import OllamaPlanner,seed,execute
    from llm_eval.harness import Ollama,load_cases,evaluate
    results={}
    def track(project,question,fn):
        t=perf_counter()
        try:
            actual,correct=fn();row={"question":question,"result":actual,"correct":bool(correct),"error":None}
        except Exception as e:
            row={"question":question,"result":None,"correct":False,"error":type(e).__name__}
        row["latency_ms"]=round((perf_counter()-t)*1000,3)
        results.setdefault(project,[]).append(row);print(project,question,row["correct"],row["error"],flush=True)
    rag=repo_root/"enterprise-rag-platform"
    index=Index(load_corpus(rag/"data/policies"));ragmodel=RagModel(chat_model=model)
    cases=json.loads((rag/"evaluation/questions.json").read_text())
    # Bounded representative subset: three answerable + one unanswerable.
    selected=[c for c in cases if c["source"]][:3]+[c for c in cases if not c["source"]][:1]
    for c in selected:
        def rag_test(c=c):
            r=answer_question(c["question"],index,selector=ragmodel,k=3)
            if r.mode=="selector-error":raise RuntimeError("Selector error")
            ok=any(x.source==c["source"] and c["quote_contains"].lower() in x.quote.lower() for x in r.citations) if c["source"] else r.status=="insufficient_evidence"
            return r.to_dict(),ok
        track("rag",c["question"],rag_test)
    router=OllamaRouter(model)
    for q,expected in [("How much PTO remains?","balance"),("What is the production access policy?","policy"),("Request leave 2027-01-04 to 2027-01-06","request_leave"),("Tell me a joke","clarify")]:
        def route_test(q=q,expected=expected):
            p=router(q);ok=p.intent==expected
            if expected=="request_leave":ok=ok and p.start=="2027-01-04" and p.end=="2027-01-06"
            if expected=="policy":ok=ok and p.topic=="security"
            return asdict(p),ok
        track("agentic",q,route_test)
    planner=OllamaPlanner(model)
    with TemporaryDirectory() as d:
        db=Path(d)/"orders.sqlite3";seed(db)
        for q,expected in [("total revenue",1050),("count completed orders",7),("revenue in the east",450),("average order value",150)]:
            def sql_test(q=q,expected=expected):
                r=execute(db,planner.plan(q));return r,len(r["rows"])==1 and r["rows"][0]["value"]==expected
            track("analytics",q,sql_test)
    eval_report=evaluate(load_cases(repo_root/"llm-eval-observability/evaluation/questions.json"),Ollama(model))
    source_revisions={}
    for repo in ("enterprise-rag-platform","agentic-enterprise-assistant","conversational-data-analyst","llm-eval-observability"):
        rev=subprocess.run(["git","rev-parse","HEAD"],cwd=repo_root/repo,capture_output=True,text=True)
        source_revisions[repo]=rev.stdout.strip() if rev.returncode==0 else None
    report={"source_revisions":source_revisions,"status":"executed","model":model,"model_digest":digest,"ollama_version":version,
            "scope":"small synthetic verification; RAG uses lexical retrieval with live evidence selection; planner results include deterministic grounding guards",
            "project_summary":{k:{"correct":sum(x["correct"] for x in v),"cases":len(v),"errors":sum(x["error"] is not None for x in v)} for k,v in results.items()},
            "projects":results,"llm_eval":eval_report}
    out.write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report["project_summary"],indent=2));print(eval_report["metrics"])
    return 1 if any(v["errors"] for v in report["project_summary"].values()) or eval_report["metrics"]["errors"] else 0

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--repo-root",type=Path,required=True);p.add_argument("--model",default="qwen3:0.6b");p.add_argument("--out",type=Path,default=Path("live-results.json"));a=p.parse_args()
    raise SystemExit(run(a.repo_root,a.model,a.out))
