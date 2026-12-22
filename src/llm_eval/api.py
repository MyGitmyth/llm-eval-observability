"""Reproducible, versioned synthetic benchmark with optional local model."""
from importlib.resources import files, as_file
from typing import Literal
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from .harness import load_cases, evaluate, regression, FirstEvidence, LexicalEvidence, Ollama
from urllib.request import urlopen
import json
app=FastAPI(title="LLM Eval & Observability",version="0.2.0")
def model_enabled():return os.getenv("ENABLE_OLLAMA")=="1"
def cases():
    with as_file(files("llm_eval").joinpath("demo_cases.json")) as p:return load_cases(p)
class Run(BaseModel):
    candidate: Literal["lexical","first","ollama"]="lexical"
    max_drop:float=Field(default=.05,ge=0,le=1)
@app.get("/",response_class=HTMLResponse,include_in_schema=False)
def home():return files("llm_eval").joinpath("demo.html").read_text(encoding="utf-8")
@app.get("/health")
def health():return {"status":"ok","model_enabled":model_enabled(),"model":os.getenv("OLLAMA_CHAT_MODEL","qwen3:4b"),"cases":len(cases())}
@app.post("/evaluate")
def run(body:Run):
    model=os.getenv("OLLAMA_CHAT_MODEL","qwen3:4b")
    if body.candidate=="ollama":
        if not model_enabled():raise HTTPException(503,"Local model is disabled; start Ollama and set ENABLE_OLLAMA=1.")
        try:
            with urlopen("http://127.0.0.1:11434/api/tags",timeout=3) as r:
                installed={m["name"] for m in json.load(r)["models"]}
            if model not in installed:raise ValueError("Required model is not installed")
        except (OSError, KeyError, TypeError, ValueError) as e:
            raise HTTPException(503,"Ollama or the configured model is unavailable; evaluation was not run.") from e
    dataset=cases();base=evaluate(dataset,FirstEvidence())
    adapter={"lexical":LexicalEvidence,"first":FirstEvidence,"ollama":lambda:Ollama(model)}[body.candidate]()
    candidate=evaluate(dataset,adapter)
    return {"baseline":base,"candidate":candidate,"gate":regression(base,candidate,body.max_drop)}
