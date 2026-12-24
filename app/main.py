"""FastAPI backend for Research AI."""
import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .config import (APP_NAME, APP_TAGLINE, CITATION_STYLES, DEFAULT_DEPTH, DEFAULT_STYLE, DEPTHS,
                     MAX_UPLOAD_MB)
from .crew import build_crew, STAGES
from .tools import get_papers, reset_corpus, set_run_options, source_catalog, to_bibtex

BASE = Path(__file__).resolve().parent.parent
UPLOAD_ROOT = BASE / "uploads"
OUTPUT_ROOT = BASE / "outputs"
UPLOAD_ROOT.mkdir(exist_ok=True)
OUTPUT_ROOT.mkdir(exist_ok=True)
app = FastAPI(title=f"{APP_NAME}", version="4.0.0")
JOBS = {}
RUN_LOCK = threading.Lock()  # the corpus and run options are shared, so one run at a time
ID_PATTERN = re.compile(r"^[0-9a-f]{10}$")


def save_job(job):
    """Write a finished (or failed) run to outputs/<id>.json so it survives a server restart."""
    try:
        (OUTPUT_ROOT / f"{job['id']}.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def load_job(job_id):
    if job_id in JOBS:
        return JOBS[job_id]
    path = OUTPUT_ROOT / f"{job_id}.json"
    if ID_PATTERN.match(job_id) and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def run_job(job_id, topic, pdf_paths, draft, sources, options):
    job = JOBS[job_id]
    with RUN_LOCK:
        try:
            reset_corpus()
            set_run_options(sources, options["depth"], options["year_from"])
            job["status"] = "running"

            def on_stage(key, raw):
                job["outputs"][key] = raw
                job["done"] = len(job["outputs"])
                job["active_stage"] = key
                job["papers"] = get_papers()

            build_crew(topic, pdf_paths, draft, on_stage, options).kickoff()
            job["status"] = "done"
        except Exception as exc:
            job["status"] = "error"
            job["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            job["active_stage"] = None
            job["papers"] = get_papers()
            job["finished"] = int(time.time())
            save_job(job)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": APP_NAME}


@app.get("/api/config")
def config():
    return {"name": APP_NAME, "tagline": APP_TAGLINE, "max_upload_mb": MAX_UPLOAD_MB,
            "sources": source_catalog(), "stages": STAGES,
            "depths": [{"key": k, "label": v["label"], "description": v["description"]} for k, v in DEPTHS.items()],
            "default_depth": DEFAULT_DEPTH, "styles": CITATION_STYLES, "default_style": DEFAULT_STYLE,
            "year": time.localtime().tm_year}


@app.post("/api/jobs")
async def create_job(topic: str = Form(...), draft: str = Form(""), sources: str = Form(""),
                     depth: str = Form(DEFAULT_DEPTH), style: str = Form(DEFAULT_STYLE),
                     year_from: str = Form(""), pdfs: list[UploadFile] = File(default=[])):
    topic = topic.strip()
    if not topic:
        raise HTTPException(400, "Please enter a research topic.")
    if depth not in DEPTHS:
        raise HTTPException(400, "Unknown research depth.")
    if style not in CITATION_STYLES:
        raise HTTPException(400, "Unknown citation style.")
    year = None
    if year_from.strip():
        if not year_from.strip().isdigit() or not 1900 <= int(year_from) <= 2100:
            raise HTTPException(400, "'Published since' must be a year between 1900 and 2100.")
        year = int(year_from)
    job_id = uuid.uuid4().hex[:10]
    job_dir = UPLOAD_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    total_bytes = 0
    try:
        for upload in pdfs:
            if not upload.filename:
                continue
            if not upload.filename.lower().endswith(".pdf"):
                raise HTTPException(400, f"{upload.filename}: only PDF files are supported.")
            destination = job_dir / Path(upload.filename).name
            with destination.open("wb") as target:
                while chunk := await upload.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_MB * 1024 * 1024:
                        raise HTTPException(413, f"Total PDF upload limit is {MAX_UPLOAD_MB} MB.")
                    target.write(chunk)
            paths.append(str(destination))
    except Exception:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    chosen = [s.strip() for s in sources.split(",") if s.strip()]
    options = {"depth": depth, "style": style, "year_from": year}
    JOBS[job_id] = {"id": job_id, "topic": topic, "status": "queued", "done": 0, "outputs": {}, "papers": [],
                    "stages": STAGES, "active_stage": None, "error": None, "options": options,
                    "created": int(time.time())}
    threading.Thread(target=run_job, args=(job_id, topic, paths, draft, chosen, options), daemon=True).start()
    return {"id": job_id}


@app.get("/api/history")
def history():
    """The ten most recent saved runs, newest first."""
    rows = []
    for path in sorted(OUTPUT_ROOT.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:10]:
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
            rows.append({"id": job["id"], "topic": job["topic"], "status": job["status"],
                         "finished": job.get("finished") or int(path.stat().st_mtime)})
        except (OSError, ValueError, KeyError):
            continue
    return rows


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = load_job(job_id)
    if job is None:
        raise HTTPException(404, "Unknown research run.")
    return job


@app.get("/api/jobs/{job_id}/bibtex")
def get_bibtex(job_id: str):
    job = load_job(job_id)
    if job is None:
        raise HTTPException(404, "Unknown research run.")
    return PlainTextResponse(to_bibtex(job.get("papers", [])), media_type="application/x-bibtex",
                             headers={"Content-Disposition": f'attachment; filename="sources-{job_id}.bib"'})


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="ui")
