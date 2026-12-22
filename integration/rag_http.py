"""Benchmark the actual Enterprise RAG API over loopback HTTP using its gold dataset."""
import argparse,json,hashlib
from pathlib import Path
from time import perf_counter
from statistics import median
from urllib.request import Request,urlopen

def benchmark(rag_repo:Path,port:int,mode:str="extractive"):
    raw=(rag_repo/"evaluation/questions.json").read_bytes()
    cases=json.loads(raw);rows=[]
    for case in cases:
        start=perf_counter();error=None
        try:
            req=Request(f"http://127.0.0.1:{port}/ask",data=json.dumps({"question":case["question"],"k":3,"mode":mode}).encode(),headers={"Content-Type":"application/json"})
            with urlopen(req,timeout=120) as r:result=json.load(r)
            expected=case["source"]
            correct=any(x["source"]==expected and case["quote_contains"].lower() in x["quote"].lower() for x in result["citations"]) if expected else result["status"]=="insufficient_evidence"
        except (OSError,ValueError,KeyError,TypeError) as exc:
            result={};correct=False;error=type(exc).__name__
        rows.append({"question":case["question"],"expected_source":case["source"],"correct":correct,"result":result,"error":error,"latency_ms":round((perf_counter()-start)*1000,3)})
    return {"integration":"Enterprise RAG FastAPI over localhost","mode":mode,"dataset_sha256":hashlib.sha256(raw).hexdigest(),"cases":len(rows),"correct":sum(r["correct"] for r in rows),"errors":sum(r["error"] is not None for r in rows),"p50_ms":median(r["latency_ms"] for r in rows),"traces":rows}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--rag-repo",type=Path,required=True);p.add_argument("--port",type=int,default=8000);p.add_argument("--mode",choices=["extractive","ollama"],default="extractive");p.add_argument("--out",type=Path)
    a=p.parse_args();r=benchmark(a.rag_repo,a.port,a.mode);text=json.dumps(r,indent=2)
    if a.out:a.out.write_text(text+"\n")
    print(text)
    if r["errors"]:raise SystemExit(1)
