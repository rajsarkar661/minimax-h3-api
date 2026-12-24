"""Private, single-worker REST bridge to the user's MiniMax H3 Kaggle notebook."""
import hmac
import json
import os
import re
import tempfile, hashlib, shutil
from starlette.background import BackgroundTask
import subprocess
import threading

from pathlib import Path
from typing import Literal
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

KERNEL = "arminalisarkar/minimax-h3-turbo-int8-video-audio-reuploaded"
KEY = os.getenv("VIDEO_API_KEY", "")
ROOT = Path(os.getenv("H3_JOB_DIR", "./jobs")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
LOCK = threading.Lock()

app = FastAPI(title="MiniMax H3 private batch API")

class Request(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    seconds: Literal[3,5,8,10,12,15] = 5
    resolution: Literal[360,480,540,720] = 480
    aspect: Literal["9:16","16:9","1:1"] = "9:16"
    sound: str = Field(default="Natural synchronized ambient sound; no music.",max_length=1000)
    seed: int = Field(default=-1, ge=-1, le=2147483647)

def auth(authorization):
    if len(KEY) < 32:
        raise HTTPException(503, "Configure VIDEO_API_KEY (at least 32 characters).")
    if not hmac.compare_digest((authorization or "").encode(), ("Bearer " + KEY).encode()):
        raise HTTPException(401, "Invalid API key")

def cli(*args, timeout=180):
    proc = subprocess.run(["kaggle","kernels",*map(str,args)],capture_output=True,text=True,timeout=timeout)
    if proc.returncode:
        raise RuntimeError("Kaggle CLI request failed. Check credentials, quota and logs.")
    return proc.stdout

def kaggle_state(ref):
    raw = cli("status",ref).lower()
    if re.search(r"\b(error|failed|failure|cancelled|canceled)\b",raw): return "failed"
    if re.search(r"\b(complete|completed|successful|success)\b",raw): return "completed"
    if re.search(r"\b(queued|running|starting|pending|submitted)\b",raw): return "running"
    return "unknown"

def patch_notebook(folder, payload):
    meta = folder/"kernel-metadata.json"
    config=json.loads(meta.read_text())
    if config.get("id") != KERNEL:
        raise RuntimeError("Unexpected notebook identity")
    file=(folder/config["code_file"]).resolve()
    if file.parent != folder.resolve() or file.suffix != ".ipynb":
        raise RuntimeError("Unexpected code file")
    nb=json.loads(file.read_text())
    changed=0
    for cell in nb["cells"]:
        if cell.get("cell_type")!="code": continue
        src=cell["source"]
        source="".join(src) if isinstance(src,list) else src
        if re.search(r"(?m)^H3_JOB = .*$",source):
            source,n=re.subn(r"(?m)^H3_JOB = .*$",lambda _: "H3_JOB = "+repr(payload),source)
            changed+=n
            cell["source"]=source.splitlines(keepends=True) if isinstance(src,list) else source
        cell["outputs"]=[]
        cell["execution_count"]=None
    if changed!=1: raise RuntimeError("Worker request variable not found exactly once")
    file.write_text(json.dumps(nb,ensure_ascii=False))
    nb.setdefault("metadata",{}).setdefault("kaggle",{}).update(isGpuEnabled=True,isInternetEnabled=True,accelerator="nvidiaTeslaT4")
    file.write_text(json.dumps(nb,ensure_ascii=False))
    config.update({"is_private":True,"enable_gpu":True,"enable_internet":True})
    meta.write_text(json.dumps(config))

def ticket(version):
    sig=hmac.new(KEY.encode(),(KERNEL+"/"+version).encode(),hashlib.sha256).hexdigest()[:32]
    return version+"-"+sig

def ref_for(jid):
    v=jid.split("-")[0]
    if not re.fullmatch(r"[1-9][0-9]{0,10}-[0-9a-f]{32}",jid) or not hmac.compare_digest(ticket(v),jid):
        raise HTTPException(404,"Unknown job")
    return KERNEL+"/"+v

@app.exception_handler(RuntimeError)
@app.exception_handler(subprocess.TimeoutExpired)
@app.exception_handler(OSError)
async def unavailable(request,exc):
    from fastapi.responses import JSONResponse
    return JSONResponse({"detail":"Kaggle request failed. Check notebook status before resubmitting."},502)

@app.get("/health")
def health():
    return {"configured":bool(len(KEY)>=32 and os.getenv("KAGGLE_API_TOKEN") and shutil.which("kaggle"))}

@app.post("/jobs", status_code=202)
def submit(body:Request,authorization:str|None=Header(default=None)):
    auth(authorization)
    if not body.prompt.strip(): raise HTTPException(422,"Empty prompt")
    if not LOCK.acquire(False): raise HTTPException(409,"Submission in progress")
    try:
        if kaggle_state(KERNEL) not in ("completed","failed"):
            raise HTTPException(409,"Kaggle is busy or status unknown")
        with tempfile.TemporaryDirectory() as tmp:
            cli("pull",KERNEL,"-p",tmp,"-m")
            patch_notebook(Path(tmp).resolve(),body.model_dump())
            out=cli("push","-p",tmp,"--accelerator","NvidiaTeslaT4")
        match=re.search(r"\bversion\s*#?\s*(\d+)\b",out,re.I)
        if not match: raise HTTPException(502,"Unconfirmed submission. Check Kaggle before retrying.")
        jid=ticket(match.group(1))
        return {"job_id":jid,"status":"submitted","status_url":"/jobs/"+jid}
    finally:
        LOCK.release()

@app.get("/jobs/{jid}")
def status(jid:str,authorization:str|None=Header(default=None)):
    auth(authorization)
    state=kaggle_state(ref_for(jid))
    return {"job_id":jid,"status":state,"video_url":f"/jobs/{jid}/video" if state=="completed" else None}

@app.get("/jobs/{jid}/video")
def video(jid:str,authorization:str|None=Header(default=None)):
    auth(authorization)
    ref=ref_for(jid)
    if kaggle_state(ref)!="completed": raise HTTPException(409,"Video is not ready")
    folder=Path(tempfile.mkdtemp()).resolve()
    try:
        cli("output",ref,"-p",folder,"--file-pattern",r".*(\.mp4|result\.json)$",timeout=300)
        manifests=list(folder.rglob("result.json"))
        if len(manifests)!=1: raise HTTPException(502,"Missing result manifest")
        data=json.loads(manifests[0].read_text())
        name=data.get("video") or ""
        if data.get("status")!="completed" or not re.fullmatch(r"h3_[\w-]+\.mp4",name):
            raise HTTPException(502,"Invalid result")
        path=(manifests[0].parent/name).resolve()
        if not path.is_relative_to(folder) or not path.is_file(): raise HTTPException(502,"Missing MP4")
        return FileResponse(path,media_type="video/mp4",filename=name,background=BackgroundTask(shutil.rmtree,folder,ignore_errors=True))
    except Exception:
        shutil.rmtree(folder,ignore_errors=True)
        raise

@app.get("/options")
def options():
    """Preset choices for the app's dropdowns. Real frame counts may vary."""
    schema = Request.model_json_schema()["properties"]
    return {key: {"choices":schema[key]["enum"], "default":schema[key]["default"]}
            for key in ("resolution","seconds","aspect")}
