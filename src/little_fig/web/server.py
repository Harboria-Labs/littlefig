"""
Little Fig — FastAPI Backend v3

Endpoints:
  GET  /api/health              — detailed hardware + system info
  POST /api/model/load          — load HF model or local path
  POST /api/model/unload        — unload current model
  GET  /api/model/status        — current model info
  GET  /api/files/browse        — browse local dirs for model files
  GET  /api/chats               — list saved chat sessions
  POST /api/chats               — create new chat session
  GET  /api/chats/{id}          — get a chat session
  DELETE /api/chats/{id}        — delete a chat session
  WS   /api/chat                — streaming chat via WebSocket
  WS   /api/terminal            — live bidirectional terminal
  POST /api/upload              — file upload
"""

import os, sys, json, time, asyncio, uuid, platform, collections, subprocess, threading, hmac
from pathlib import Path
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, HTTPException, Query, Header
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

# ── State ─────────────────────────────────────────────────────────────────────

_model = None
_model_id = None
_hw = None
_loading = False
_log_buffer = collections.deque(maxlen=500)
_training = False
_train_thread = None
_training_state = {
    "status": "idle", "run_id": None, "project_name": None,
    "model_id": None, "dataset": None, "output_dir": None,
    "started_at": None, "finished_at": None, "error": None,
}

UPLOAD_DIR = Path(os.getcwd()) / ".fig_uploads"
CHATS_DIR = Path(os.getcwd()) / ".fig_chats"
UPLOAD_DIR.mkdir(exist_ok=True)
CHATS_DIR.mkdir(exist_ok=True)


def _log(msg: str):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    _log_buffer.append(line)
    print(line, flush=True)


def _authorize_studio(authorization: Optional[str] = None):
    """Optional bearer-token protection for Outerflow's training controls."""
    expected = os.environ.get("LITTLE_FIG_STUDIO_TOKEN", "").strip()
    if not expected:
        return
    supplied = (authorization or "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(401, "Invalid or missing Little Fig studio token")


def _get_hw():
    global _hw
    if _hw is None:
        try:
            from little_fig import detect_hardware
            _hw = detect_hardware()
        except Exception:
            import psutil
            _hw = {"device": "cpu", "gpu_available": False,
                   "cpu_cores": os.cpu_count(),
                   "ram_total_gb": round(psutil.virtual_memory().total/(1024**3),1),
                   "ram_available_gb": round(psutil.virtual_memory().available/(1024**3),1)}
    return _hw


# ── App ───────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    _get_hw(); _log("Server started"); yield

app = FastAPI(title="Little Fig", version="0.6.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATIC_DIR = Path(__file__).parent / "static"
if (STATIC_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="assets")


@app.get("/")
async def index():
    p = STATIC_DIR / "index.html"
    return FileResponse(str(p)) if p.exists() else JSONResponse({"error": "No frontend"}, 500)


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={}, status_code=204)


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    import psutil
    hw = _get_hw()
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(os.getcwd())
    return {
        "status": "ok", "version": "0.6.0",
        "platform": {"os": platform.system(), "os_version": platform.version()[:60],
                      "python": sys.version.split()[0], "arch": platform.machine()},
        "hardware": {
            "device": hw.get("device","cpu"),
            "gpu": hw.get("gpu_name") if hw.get("gpu_available") else None,
            "gpu_vram_gb": hw.get("gpu_vram_gb"),
            "cpu_cores": hw.get("cpu_cores"),
            "cpu_name": platform.processor()[:40] or "CPU",
            "ram_total_gb": round(mem.total/(1024**3),1),
            "ram_available_gb": round(mem.available/(1024**3),1),
            "ram_used_pct": mem.percent,
            "disk_total_gb": round(disk.total/(1024**3),1),
            "disk_free_gb": round(disk.free/(1024**3),1),
            "torch_version": hw.get("torch_version","N/A"),
        },
        "model_loaded": _model_id,
    }


# ── Model ─────────────────────────────────────────────────────────────────────

@app.post("/api/model/load")
async def load_model(body: dict):
    global _model, _model_id, _loading
    mid = body.get("model_id","").strip()
    if not mid: raise HTTPException(400, "model_id required")
    if _loading: raise HTTPException(409, "Already loading")
    _loading = True; _log(f"Loading: {mid}")
    try:
        from little_fig.model import FigLanguageModel
        _model = FigLanguageModel.from_pretrained(mid, hw=_get_hw())
        _model_id = mid; _log(f"✓ Loaded: {mid}")
        return {"status": "loaded", "model_id": mid}
    except Exception as e:
        _log(f"✗ Load failed: {e}"); raise HTTPException(500, str(e))
    finally: _loading = False


@app.post("/api/model/unload")
async def unload_model():
    global _model, _model_id
    old = _model_id; _model = None; _model_id = None; _log(f"Unloaded: {old}")
    return {"status": "unloaded"}


@app.get("/api/model/status")
async def model_status():
    return {"loaded": _model is not None, "model_id": _model_id, "loading": _loading}


# ── File Browser ──────────────────────────────────────────────────────────────

@app.get("/api/files/browse")
async def browse_files(path: str = Query(default=".")):
    try:
        target = Path(path).resolve()
        if not target.exists(): raise HTTPException(404, "Not found")
        entries = []
        if target.is_dir():
            for item in sorted(target.iterdir()):
                try:
                    is_dir = item.is_dir()
                    ext = item.suffix.lower()
                    is_model = ext in {'.gguf','.safetensors','.bin','.pt','.pth','.json','.jsonl','.yaml','.yml','.txt'}
                    if is_dir or is_model:
                        size = item.stat().st_size if not is_dir else 0
                        entries.append({"name":item.name,"path":str(item),"is_dir":is_dir,
                                        "size":size,"size_human":_human_size(size) if not is_dir else ""})
                except PermissionError: continue
        return {"current":str(target),"parent":str(target.parent),"entries":entries}
    except PermissionError: raise HTTPException(403,"Permission denied")


def _human_size(s):
    for u in ["B","KB","MB","GB"]:
        if s<1024: return f"{s:.1f} {u}" if u!="B" else f"{s} B"
        s/=1024
    return f"{s:.1f} TB"


# ── Chat History ──────────────────────────────────────────────────────────────

@app.get("/api/chats")
async def list_chats():
    chats = []
    for f in sorted(CHATS_DIR.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            data = json.loads(f.read_text())
            chats.append({"id": f.stem, "title": data.get("title","Untitled"),
                          "created": data.get("created",""), "message_count": len(data.get("messages",[]))})
        except: continue
    return {"chats": chats}


@app.post("/api/chats")
async def create_chat(body: dict = {}):
    chat_id = uuid.uuid4().hex[:12]
    data = {"id": chat_id, "title": body.get("title","New Chat"),
            "created": datetime.now().isoformat(), "messages": [], "model_id": _model_id}
    (CHATS_DIR / f"{chat_id}.json").write_text(json.dumps(data, indent=2))
    return data


@app.get("/api/chats/{chat_id}")
async def get_chat(chat_id: str):
    p = CHATS_DIR / f"{chat_id}.json"
    if not p.exists(): raise HTTPException(404, "Chat not found")
    return json.loads(p.read_text())


@app.put("/api/chats/{chat_id}")
async def save_chat(chat_id: str, body: dict):
    p = CHATS_DIR / f"{chat_id}.json"
    body["id"] = chat_id
    p.write_text(json.dumps(body, indent=2))
    return {"status": "saved"}


@app.delete("/api/chats/{chat_id}")
async def delete_chat(chat_id: str):
    p = CHATS_DIR / f"{chat_id}.json"
    if p.exists(): p.unlink()
    return {"status": "deleted"}


# ── Ember Memory ──────────────────────────────────────────────────────────────

@app.post("/api/ember/generate-training-data")
async def generate_ember_training_data(body: dict = {}):
    """Generate memory-operation training data from Ember's cognitive modules."""
    n = body.get("n_examples", 500)
    _log(f"Generating {n} Ember memory training examples…")
    try:
        from little_fig.engine.ember_integration import EmberTrainingDataGenerator
        gen = EmberTrainingDataGenerator()
        output_path = str(Path(os.getcwd()) / "data" / "ember_memory_train.jsonl")
        Path(output_path).parent.mkdir(exist_ok=True)
        gen.generate_jsonl(n_examples=n, path=output_path)
        _log(f"✓ Generated {n} examples → {output_path}")
        return {"status": "generated", "path": output_path, "n_examples": n}
    except Exception as e:
        _log(f"✗ Generation failed: {e}")
        raise HTTPException(500, str(e))


@app.get("/api/ember/status")
async def ember_status():
    """Check if Ember's Diaries is available."""
    try:
        from embers import EmberDB
        return {"available": True, "version": "installed"}
    except ImportError:
        return {"available": False, "install": "pip install embers-diaries"}


# ── Push to Hub ───────────────────────────────────────────────────────────────

@app.post("/api/model/push")
async def push_to_hub(body: dict):
    """Push the latest checkpoint or loaded model to HuggingFace Hub."""
    repo_id = body.get("repo_id", "").strip()
    if not repo_id:
        raise HTTPException(400, "repo_id required (e.g. 'username/my-model')")

    private = body.get("private", False)
    checkpoint_path = body.get("checkpoint_path", "").strip()
    merge = body.get("merge", True)

    _log(f"🚀 Pushing to Hub: {repo_id}")

    try:
        if checkpoint_path:
            # Push a specific checkpoint adapter
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(repo_id, exist_ok=True, private=private)
            api.upload_folder(
                folder_path=checkpoint_path,
                repo_id=repo_id,
                commit_message=f"Upload adapter from {os.path.basename(checkpoint_path)}",
            )
            _log(f"✓ Adapter pushed to https://huggingface.co/{repo_id}")
            return {"status": "pushed", "url": f"https://huggingface.co/{repo_id}", "type": "adapter"}
        else:
            raise HTTPException(400, "checkpoint_path required")

    except Exception as e:
        _log(f"✗ Push failed: {e}")
        raise HTTPException(500, str(e))


@app.post("/api/model/export")
async def export_model(body: dict):
    """Merge LoRA adapter into base model and save locally."""
    base_model = body.get("base_model", "").strip()
    adapter_path = body.get("adapter_path", "").strip()
    output_name = body.get("output_name", "merged_model").strip()

    if not base_model or not adapter_path:
        raise HTTPException(400, "base_model and adapter_path required")

    output_dir = str(Path(os.getcwd()) / "merged_models" / output_name)

    _log(f"🔀 Merging adapter into {base_model}...")

    try:
        from little_fig.engine.model import FigModel
        from little_fig.engine.tier import TrainingTier

        fig = FigModel.from_pretrained(base_model, lora_r=16, lora_alpha=32)
        fig.load_adapter(adapter_path)
        fig.merge_and_export(output_dir)

        size_mb = sum(
            os.path.getsize(os.path.join(output_dir, f))
            for f in os.listdir(output_dir)
            if os.path.isfile(os.path.join(output_dir, f))
        ) / (1024 ** 2)

        _log(f"✓ Merged model saved: {output_dir} ({size_mb:.0f} MB)")
        return {"status": "exported", "path": output_dir, "size_mb": round(size_mb)}

    except Exception as e:
        _log(f"✗ Export failed: {e}")
        raise HTTPException(500, str(e))


# ── Checkpoints ───────────────────────────────────────────────────────────────

@app.get("/api/checkpoints")
async def list_checkpoints():
    """List saved training checkpoints."""
    ckpt_dir = Path(os.getcwd()) / "checkpoints"
    if not ckpt_dir.exists():
        return {"checkpoints": []}
    checkpoints = []
    for d in sorted(ckpt_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if d.is_dir():
            meta_path = d / "training_state.json"
            meta = {}
            if meta_path.exists():
                try: meta = json.loads(meta_path.read_text())
                except: pass
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            checkpoints.append({
                "name": d.name, "path": str(d),
                "size_human": _human_size(size),
                "step": meta.get("step"), "tier": meta.get("tier"),
                "created": datetime.fromtimestamp(d.stat().st_mtime).isoformat(),
            })
    return {"checkpoints": checkpoints}


# ── Training ──────────────────────────────────────────────────────────────────

def _training_snapshot():
    return {"training": _training, **_training_state}


@app.get("/api/logs")
async def get_logs(tail: int = Query(default=100, ge=1, le=500), authorization: Optional[str] = Header(default=None)):
    _authorize_studio(authorization)
    """Return recent engine logs for an external studio UI."""
    return {"logs": list(_log_buffer)[-tail:], "count": len(_log_buffer)}


@app.post("/api/train/start")
async def start_training(body: dict, authorization: Optional[str] = Header(default=None)):
    """Start a Little Fig training run in a background thread."""
    _authorize_studio(authorization)
    global _training, _train_thread, _training_state
    if _training:
        raise HTTPException(409, "Training already in progress")

    model_id = str(body.get("model_id", "")).strip()
    if not model_id:
        raise HTTPException(400, "model_id required")

    dataset = str(body.get("dataset", "")).strip()
    local_file = str(body.get("local_file", "")).strip()
    if not dataset and not local_file and not body.get("ember_mode", False):
        raise HTTPException(400, "Choose a local dataset file or a Hugging Face dataset ID")

    if local_file:
        dataset_path = Path(local_file).expanduser().resolve()
        if not dataset_path.is_file():
            raise HTTPException(400, f"Dataset file does not exist: {dataset_path}")
        if dataset_path.suffix.lower() not in {".json", ".jsonl"}:
            raise HTTPException(400, "Local training datasets must be .json or .jsonl")
        local_file = str(dataset_path)

    project_name = str(body.get("project_name", "Untitled project")).strip()[:120]
    output_dir = str(body.get("output_dir", "")).strip()
    if not output_dir:
        slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in project_name).strip("-") or "training"
        output_dir = str(Path("./checkpoints") / slug / datetime.now().strftime("%Y%m%d_%H%M%S"))

    run_id = uuid.uuid4().hex[:12]
    _training = True
    _training_state = {
        "status": "starting", "run_id": run_id, "project_name": project_name,
        "model_id": model_id, "dataset": local_file or dataset,
        "output_dir": output_dir, "started_at": datetime.now().isoformat(),
        "finished_at": None, "error": None,
    }
    _log(f"🏋️ Starting Little Fig run {run_id}: {model_id}")
    _log(f"   Project: {project_name}")
    _log(f"   Dataset: {local_file or dataset}")
    _log(f"   Output: {output_dir}")

    def _run():
        global _training, _training_state
        try:
            from little_fig.engine.model import FigModel
            from little_fig.engine.trainer import FigTrainer, FigTrainingConfig

            tier = str(body.get("tier", "streaming_lora"))
            if tier not in {"auto", "streaming_lora", "lisa", "mezo", "lomo"}:
                raise ValueError(f"Unsupported training tier: {tier}")

            config = FigTrainingConfig(
                tier=None if tier == "auto" else tier,
                num_epochs=int(body.get("epochs", 3)),
                batch_size=int(body.get("batch_size", 1)),
                gradient_accumulation_steps=int(body.get("gradient_accumulation_steps", 1)),
                learning_rate=float(body.get("learning_rate", 1e-4)),
                max_seq_length=int(body.get("max_seq_length", 4096)),
                lora_r=int(body.get("lora_r", 16)),
                lora_alpha=int(body.get("lora_alpha", 32)),
                lora_dropout=float(body.get("lora_dropout", 0.05)),
                weight_decay=float(body.get("weight_decay", 0.01)),
                logging_steps=int(body.get("logging_steps", 1)),
                save_steps=int(body.get("save_steps", 100)),
                use_packing=bool(body.get("use_packing", False)),
                activation_checkpointing=bool(body.get("activation_checkpointing", True)),
                memory_mode=str(body.get("memory_mode", "fast")),
                use_pipeline=bool(body.get("use_pipeline", True)),
                output_dir=output_dir,
            )
            if config.num_epochs < 1 or config.batch_size < 1 or config.gradient_accumulation_steps < 1:
                raise ValueError("Epochs, batch size and gradient accumulation must be at least 1")
            if config.max_seq_length < 128 or config.max_seq_length > 32768:
                raise ValueError("Sequence length must be between 128 and 32768")
            if config.lora_r < 1 or config.lora_alpha < 1:
                raise ValueError("LoRA rank and alpha must be at least 1")
            if config.learning_rate <= 0:
                raise ValueError("Learning rate must be positive")
            if config.memory_mode not in {"fast", "figcache", "lowram"}:
                raise ValueError("memory_mode must be fast, figcache or lowram")

            _training_state["status"] = "loading_model"
            _log("   Loading model with FigQuant and LoRA...")
            from little_fig.engine.tier import TrainingTier
            fig_model = FigModel.from_pretrained(
                model_id,
                lora_r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                # FigModel needs a concrete adapter-loading tier. The trainer
                # separately performs automatic tier selection when requested.
                tier=config.training_tier or TrainingTier.STREAMING_LORA,
            )

            trainer = FigTrainer(fig_model, config)
            _training_state["status"] = "loading_dataset"
            if bool(body.get("ember_mode", False)):
                n = int(body.get("ember_examples", 500))
                _log(f"   Loading Ember dataset ({n} examples)...")
                trainer.load_ember_dataset(n_examples=n)
            elif local_file:
                _log(f"   Loading local dataset: {local_file}")
                trainer.load_dataset(local_file)
            else:
                _log(f"   Loading Hugging Face dataset: {dataset}")
                trainer.load_dataset(dataset)

            if trainer.dataloader is None or len(trainer.dataloader) == 0:
                raise ValueError("Dataset produced zero training batches. Check dataset size, batch size and drop_last behavior.")

            _training_state["status"] = "training"
            _log("   Training started...")
            trainer.train()
            _training_state["status"] = "completed"
            _log(f"✓ Training complete. Adapter/checkpoints: {output_dir}")

        except Exception as e:
            _training_state["status"] = "failed"
            _training_state["error"] = str(e)
            _log(f"✗ Training error: {type(e).__name__}: {e}")
        finally:
            _training = False
            _training_state["finished_at"] = datetime.now().isoformat()

    _train_thread = threading.Thread(target=_run, daemon=True)
    _train_thread.start()
    return {"status": "started", "run_id": run_id, "model_id": model_id, "output_dir": output_dir}


@app.get("/api/train/status")
async def train_status(authorization: Optional[str] = Header(default=None)):
    _authorize_studio(authorization)
    return _training_snapshot()


@app.post("/api/train/stop")
async def stop_training(authorization: Optional[str] = Header(default=None)):
    _authorize_studio(authorization)
    # There is no cooperative cancellation hook in FigTrainer yet.
    if _training:
        raise HTTPException(501, "Training cancellation is not yet supported.")
    return {"status": "idle"}


# ── Benchmarks ────────────────────────────────────────────────────────────────

_bench_running = False
_bench_results = None

@app.post("/api/bench/run")
async def run_benchmarks():
    """Run comprehensive benchmarks in background thread."""
    global _bench_running, _bench_results
    if _bench_running:
        raise HTTPException(409, "Benchmarks already running")
    _bench_running = True
    _bench_results = None
    _log("📊 Running full benchmark suite (background)...")

    def _run():
        global _bench_running, _bench_results
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            import time as _t
            import psutil
            import gc
            from little_fig.engine.figquant import figquant_quantize, figquant_dequantize, measure_quality
            from little_fig.engine.figkernel import (
                FigRMSNorm, FigSwiGLU, FigCrossEntropy,
                fig_fused_linear_lora, fig_chunked_cross_entropy,
            )

            results = {}
            device = "cuda" if torch.cuda.is_available() else "cpu"

            _log("   [1/5] FigQuant quality...")
            W = torch.randn(2048, 768)
            fq = figquant_quantize(W, group_size=128, n_iters=8)
            qual = measure_quality(W, fq)
            results["figquant"] = {
                "cosine_similarity": round(qual["cosine_similarity"], 6),
                "mse": round(qual["mse"], 6),
                "snr_db": round(qual["snr_db"], 1),
                "bits_per_param": round(qual["bits_per_param"], 2),
                "compression_ratio": round(qual["compression_ratio"], 1),
            }
            _bench_results = dict(results)

            _log("   [2/5] FigKernel benchmarks...")
            hidden = 2048; inter = 5504; batch, seq = 4, 256
            x = torch.randn(batch, seq, hidden, device=device)
            weight = torch.ones(hidden, device=device)
            norm = FigRMSNorm(hidden).to(device)

            times = []
            for _ in range(5):
                t0 = _t.time()
                for _ in range(20):
                    _ = x.pow(2).mean(-1, keepdim=True); _ = x * torch.rsqrt(_ + 1e-6) * weight
                times.append((_t.time() - t0) / 20 * 1000)
            rmsnorm_std_ms = sum(times) / len(times)

            times = []
            for _ in range(5):
                t0 = _t.time()
                for _ in range(20): _ = norm(x)
                times.append((_t.time() - t0) / 20 * 1000)
            rmsnorm_fig_ms = sum(times) / len(times)

            swiglu = FigSwiGLU(hidden, inter).to(device)
            x_mlp = torch.randn(batch, seq, hidden, device=device)
            gate_w = torch.randn(inter, hidden, device=device)
            up_w = torch.randn(inter, hidden, device=device)
            down_w = torch.randn(hidden, inter, device=device)

            times = []
            for _ in range(5):
                t0 = _t.time()
                for _ in range(10):
                    g = F.silu(F.linear(x_mlp, gate_w)); u = F.linear(x_mlp, up_w); _ = F.linear(g * u, down_w)
                times.append((_t.time() - t0) / 10 * 1000)
            swiglu_std_ms = sum(times) / len(times)

            times = []
            for _ in range(5):
                t0 = _t.time()
                for _ in range(10): _ = swiglu(x_mlp)
                times.append((_t.time() - t0) / 10 * 1000)
            swiglu_fig_ms = sum(times) / len(times)

            vocab_size = 32000; n_tokens = batch * seq
            hidden_flat = torch.randn(n_tokens, hidden, device=device)
            lm_head = torch.randn(vocab_size, hidden, device=device)
            targets = torch.randint(0, vocab_size, (n_tokens,), device=device)

            times = []
            for _ in range(3):
                t0 = _t.time(); logits = F.linear(hidden_flat, lm_head); _ = F.cross_entropy(logits, targets)
                times.append((_t.time() - t0) * 1000)
            ce_std_ms = sum(times) / len(times)

            times = []
            for _ in range(3):
                t0 = _t.time(); _ = fig_chunked_cross_entropy(hidden_flat, lm_head, targets, chunk_size=8192)
                times.append((_t.time() - t0) * 1000)
            ce_fig_ms = sum(times) / len(times)

            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                logits = F.linear(hidden_flat, lm_head); _ = F.cross_entropy(logits, targets)
                ce_std_mem_mb = torch.cuda.max_memory_allocated() / 1e6
                torch.cuda.reset_peak_memory_stats()
                _ = fig_chunked_cross_entropy(hidden_flat, lm_head, targets, chunk_size=8192)
                ce_fig_mem_mb = torch.cuda.max_memory_allocated() / 1e6
            else:
                ce_std_mem_mb = n_tokens * vocab_size * 4 / 1e6
                ce_fig_mem_mb = n_tokens * 8192 * 4 / 1e6

            W_base = torch.randn(hidden, hidden, device=device)
            lora_A = torch.randn(hidden, 16, device=device)
            lora_B = torch.randn(16, hidden, device=device)
            x_lin = torch.randn(batch, seq, hidden, device=device)

            times = []
            for _ in range(5):
                t0 = _t.time()
                for _ in range(20): h = F.linear(x_lin, W_base); h = h + (x_lin @ lora_A) @ lora_B * 2.0
                times.append((_t.time() - t0) / 20 * 1000)
            lora_std_ms = sum(times) / len(times)

            times = []
            for _ in range(5):
                t0 = _t.time()
                for _ in range(20): _ = fig_fused_linear_lora(x_lin, W_base, lora_A, lora_B, 2.0)
                times.append((_t.time() - t0) / 20 * 1000)
            lora_fig_ms = sum(times) / len(times)

            results["figkernel"] = {
                "rmsnorm_standard_ms": round(rmsnorm_std_ms, 3), "rmsnorm_fig_ms": round(rmsnorm_fig_ms, 3),
                "rmsnorm_speedup": round(rmsnorm_std_ms / max(rmsnorm_fig_ms, 0.001), 2),
                "swiglu_standard_ms": round(swiglu_std_ms, 3), "swiglu_fig_ms": round(swiglu_fig_ms, 3),
                "swiglu_speedup": round(swiglu_std_ms / max(swiglu_fig_ms, 0.001), 2),
                "crossentropy_standard_ms": round(ce_std_ms, 2), "crossentropy_fig_ms": round(ce_fig_ms, 2),
                "crossentropy_speedup": round(ce_std_ms / max(ce_fig_ms, 0.01), 2),
                "crossentropy_std_mem_mb": round(ce_std_mem_mb, 1), "crossentropy_fig_mem_mb": round(ce_fig_mem_mb, 1),
                "crossentropy_mem_savings": round(ce_std_mem_mb / max(ce_fig_mem_mb, 0.01), 1),
                "linear_lora_standard_ms": round(lora_std_ms, 3), "linear_lora_fig_ms": round(lora_fig_ms, 3),
                "linear_lora_speedup": round(lora_std_ms / max(lora_fig_ms, 0.001), 2),
            }
            _bench_results = dict(results)

            _log("   [3/5] Inference speed...")
            inference_results = {}
            if _model is not None:
                try:
                    tokenizer = _model.tokenizer
                    test_prompt = "The meaning of life is"
                    inputs = tokenizer(test_prompt, return_tensors="pt")
                    input_ids = inputs["input_ids"].to(device)
                    with torch.no_grad():
                        _model.model.eval()
                        _ = _model.model.generate(input_ids, max_new_tokens=5, do_sample=False)
                    for length in [32, 64, 128]:
                        t0 = _t.time()
                        with torch.no_grad():
                            out = _model.model.generate(input_ids, max_new_tokens=length, do_sample=False)
                        elapsed = _t.time() - t0
                        n_gen = out.shape[1] - input_ids.shape[1]
                        inference_results[f"gen_{length}_tok_per_sec"] = round(n_gen / max(elapsed, 0.001), 1)
                        inference_results[f"gen_{length}_time_s"] = round(elapsed, 3)
                    t0 = _t.time()
                    with torch.no_grad(): _ = _model.model.generate(input_ids, max_new_tokens=1, do_sample=False)
                    inference_results["ttft_ms"] = round((_t.time() - t0) * 1000, 1)
                except Exception as e:
                    inference_results["error"] = str(e)
            else:
                inference_results["error"] = "No model loaded"
            results["inference"] = inference_results
            _bench_results = dict(results)

            _log("   [4/5] Training throughput...")
            training_results = {}
            if _model is not None:
                try:
                    tokenizer = _model.tokenizer
                    texts = ["The quick brown fox.", "Machine learning models.", "GPU acceleration.", "Little Fig trains LLMs."]
                    batch_enc = tokenizer(texts, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
                    input_ids = batch_enc["input_ids"].to(device)
                    attention_mask = batch_enc["attention_mask"].to(device)
                    _model.model.train()
                    optimizer = torch.optim.AdamW([p for p in _model.parameters() if p.requires_grad], lr=2e-4)
                    outputs = _model.model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
                    outputs.loss.backward(); optimizer.zero_grad()
                    n_steps = 5; t0 = _t.time(); total_tokens = 0
                    for step in range(n_steps):
                        outputs = _model.model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
                        outputs.loss.backward(); optimizer.step(); optimizer.zero_grad()
                        total_tokens += attention_mask.sum().item()
                    elapsed = _t.time() - t0
                    training_results = {"steps": n_steps, "total_time_s": round(elapsed, 2),
                        "step_time_ms": round(elapsed / n_steps * 1000, 1),
                        "tokens_per_sec": round(total_tokens / elapsed, 1),
                        "samples_per_sec": round(n_steps * len(texts) / elapsed, 2),
                        "last_loss": round(outputs.loss.item(), 4)}
                    _model.model.eval()
                except Exception as e:
                    training_results["error"] = str(e)
            else:
                training_results["error"] = "No model loaded"
            results["training"] = training_results
            _bench_results = dict(results)

            _log("   [5/5] Memory profiling...")
            mem = psutil.virtual_memory()
            memory_results = {"system_ram_total_gb": round(mem.total / 1e9, 1),
                "system_ram_used_gb": round(mem.used / 1e9, 1),
                "system_ram_available_gb": round(mem.available / 1e9, 1),
                "system_ram_percent": mem.percent}
            if device == "cuda":
                memory_results["gpu_vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_mem / 1e9, 1)
                memory_results["gpu_vram_allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
                memory_results["gpu_vram_reserved_gb"] = round(torch.cuda.memory_reserved() / 1e9, 2)
                memory_results["gpu_vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if _model is not None:
                model_params_bytes = sum(p.numel() * p.element_size() for p in _model.parameters())
                trainable_bytes = sum(p.numel() * p.element_size() for p in _model.parameters() if p.requires_grad)
                memory_results["model_total_mb"] = round(model_params_bytes / 1e6, 1)
                memory_results["model_trainable_mb"] = round(trainable_bytes / 1e6, 1)
                memory_results["model_frozen_mb"] = round((model_params_bytes - trainable_bytes) / 1e6, 1)
                memory_results["model_name"] = _model_id or "unknown"
                memory_results["trainable_params"] = sum(p.numel() for p in _model.parameters() if p.requires_grad)
                memory_results["total_params"] = sum(p.numel() for p in _model.parameters())
                memory_results["optimizer_est_mb"] = round(trainable_bytes * 2 / 1e6, 1)
                memory_results["total_training_est_mb"] = round(model_params_bytes / 1e6 + trainable_bytes * 2 / 1e6, 1)
            results["memory"] = memory_results
            _bench_results = results
            _log("✓ Full benchmark suite complete")
        except Exception as e:
            _log(f"✗ Benchmark error: {e}")
            _bench_results = {"_error": str(e)}
        finally:
            _bench_running = False

    threading.Thread(target=_run, daemon=True).start()
    return {"status": "started"}


@app.get("/api/bench/status")
async def bench_status():
    return {"running": _bench_running, "results": _bench_results}

# ── CogMemBench ──────────────────────────────────────────────────────────────

_cogmem_running = False
_cogmem_results = None

@app.post("/api/bench/cogmem")
async def run_cogmembench(body: dict = {}):
    """Run CogMemBench in background thread."""
    global _cogmem_running, _cogmem_results
    if _cogmem_running:
        raise HTTPException(409, "CogMemBench already running")
    if _model is None:
        raise HTTPException(400, "Load a model first")

    per_axis = int(body.get("per_axis", 20))
    max_cases = int(body.get("max_cases", 100))

    _cogmem_running = True
    _cogmem_results = None
    _log(f"🧠 Running CogMemBench ({per_axis}/axis, max {max_cases})...")

    def _run():
        global _cogmem_running, _cogmem_results
        try:
            sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "cogmembench"))
            from cogmembench import CogMemRunner

            runner = CogMemRunner(per_axis=per_axis)
            def model_fn(prompt):
                return _model.generate(prompt, max_new_tokens=200)

            results = runner.run(model_fn=model_fn, max_cases=max_cases, verbose=False)
            _cogmem_results = results
            _log(f"✓ CogMemBench complete: Score={results['cogmem_score']}/100")
        except Exception as e:
            _log(f"✗ CogMemBench error: {e}")
            _cogmem_results = {"_error": str(e)}
        finally:
            _cogmem_running = False

    threading.Thread(target=_run, daemon=True).start()
    return {"status": "started"}


@app.get("/api/bench/cogmem/status")
async def cogmem_status():
    return {"running": _cogmem_running, "results": _cogmem_results}


# ── Standard LLM Benchmarks (via lm-eval-harness) ────────────────────────────

BENCHMARK_REGISTRY = {
    # Knowledge & Reasoning
    "mmlu":         {"tasks": ["mmlu"], "num_fewshot": 5, "metric": "acc,none", "category": "knowledge"},
    "hellaswag":    {"tasks": ["hellaswag"], "num_fewshot": 10, "metric": "acc_norm,none", "category": "knowledge"},
    "arc_easy":     {"tasks": ["arc_easy"], "num_fewshot": 25, "metric": "acc_norm,none", "category": "knowledge"},
    "arc_challenge":{"tasks": ["arc_challenge"], "num_fewshot": 25, "metric": "acc_norm,none", "category": "knowledge"},
    "truthfulqa":   {"tasks": ["truthfulqa_mc2"], "num_fewshot": 0, "metric": "acc,none", "category": "knowledge"},
    "winogrande":   {"tasks": ["winogrande"], "num_fewshot": 5, "metric": "acc,none", "category": "knowledge"},
    # Math
    "gsm8k":        {"tasks": ["gsm8k"], "num_fewshot": 5, "metric": "exact_match,strict-match", "category": "math"},
    # Coding
    "humaneval":    {"tasks": ["humaneval"], "num_fewshot": 0, "metric": "pass@1,none", "category": "code"},
    # Language
    "boolq":        {"tasks": ["boolq"], "num_fewshot": 0, "metric": "acc,none", "category": "language"},
}

_eval_running = False
_eval_results = {}
_eval_thread = None


@app.get("/api/eval/benchmarks")
async def list_benchmarks():
    """List available standard benchmarks."""
    return {"benchmarks": {k: {"category": v["category"], "metric": v["metric"]} for k, v in BENCHMARK_REGISTRY.items()}}


@app.post("/api/eval/run")
async def run_eval(body: dict):
    """Run standard benchmarks on the loaded model in a background thread.

    Returns immediately. Poll /api/eval/status for progress.

    Body:
        benchmarks: list of benchmark names (e.g. ["mmlu", "hellaswag", "gsm8k"])
        limit: int — number of samples per task (default 50, use null for full)
    """
    global _eval_running, _eval_results, _eval_thread
    if _eval_running:
        raise HTTPException(409, "Evaluation already in progress")
    if _model is None:
        raise HTTPException(400, "Load a model first")

    benchmarks = body.get("benchmarks", ["hellaswag", "arc_easy", "truthfulqa"])
    limit = body.get("limit", 50)

    # Validate benchmark names
    invalid = [b for b in benchmarks if b not in BENCHMARK_REGISTRY]
    if invalid:
        raise HTTPException(400, f"Unknown benchmarks: {invalid}. Available: {list(BENCHMARK_REGISTRY.keys())}")

    _eval_running = True
    _eval_results = {}
    _log(f"📋 Running standard evals in background: {benchmarks} (limit={limit})...")

    def _run_eval():
        global _eval_running, _eval_results
        try:
            import lm_eval
            from lm_eval.models.huggingface import HFLM

            # Wrap the loaded model
            lm = HFLM(
                pretrained=_model.model,
                tokenizer=_model.tokenizer,
                batch_size=4,
            )

            results_out = {}
            for b in benchmarks:
                cfg = BENCHMARK_REGISTRY[b]
                _log(f"   Running {b}...")
                try:
                    kwargs = {}
                    if b == "humaneval":
                        kwargs["confirm_run_unsafe_code"] = True

                    raw = lm_eval.simple_evaluate(
                        model=lm,
                        tasks=cfg["tasks"],
                        num_fewshot=cfg["num_fewshot"],
                        limit=limit,
                        log_samples=False,
                        **kwargs,
                    )

                    # Extract the score
                    task_results = raw.get("results", {})
                    score = None
                    primary_task = cfg["tasks"][0]
                    if primary_task in task_results:
                        score = task_results[primary_task].get(cfg["metric"])
                        if score is None:
                            for k, v in task_results[primary_task].items():
                                if k.startswith("acc") or k.startswith("exact_match") or k.startswith("pass@"):
                                    score = v
                                    break
                    else:
                        for k, v in task_results.items():
                            if cfg["metric"] in v:
                                score = v[cfg["metric"]]
                                break

                    results_out[b] = {
                        "score": round(score * 100, 1) if score is not None else None,
                        "metric": cfg["metric"].split(",")[0],
                        "num_samples": limit,
                        "category": cfg["category"],
                        "raw": {k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")}
                                for k, v in task_results.items()},
                    }
                    _log(f"   ✓ {b}: {results_out[b]['score']}%")
                except Exception as e:
                    results_out[b] = {"score": None, "error": str(e), "category": cfg["category"]}
                    _log(f"   ✗ {b}: {e}")

                # Update results incrementally so status endpoint shows progress
                _eval_results = dict(results_out)

            _log(f"✓ Standard eval complete: {len(results_out)} benchmarks")

        except ImportError:
            _log("✗ lm-eval not installed. Run: pip install lm-eval")
            _eval_results = {"_error": "lm-eval not installed"}
        except Exception as e:
            _log(f"✗ Eval error: {e}")
            _eval_results = {"_error": str(e)}
        finally:
            _eval_running = False

    _eval_thread = threading.Thread(target=_run_eval, daemon=True)
    _eval_thread.start()
    return {"status": "started", "benchmarks": benchmarks, "limit": limit}


@app.get("/api/eval/status")
async def eval_status():
    return {"running": _eval_running, "results": _eval_results}


# ── Auto-Chat Arena (models talk to each other) ──────────────────────────────

_autochat_running = False
_autochat_log = []


@app.post("/api/arena/autochat")
async def start_autochat(body: dict):
    """Start auto-chat in background thread. Poll /api/arena/autochat/status for messages."""
    global _autochat_running, _autochat_log
    if _autochat_running:
        raise HTTPException(409, "Auto-chat already running")
    if _model is None:
        raise HTTPException(400, "Load a model first")

    topic = body.get("topic", "What's the most interesting thing about consciousness?")
    turns = int(body.get("turns", 5))
    system_a = body.get("system_a", "You are a helpful, thoughtful AI assistant. Respond conversationally.")
    system_b = body.get("system_b", "You are a curious, intelligent human having a conversation. Ask follow-up questions and share your thoughts.")

    _autochat_running = True
    _autochat_log = [{"role": "Human", "content": topic, "turn": 0}]
    _log(f"🗣️ Auto-chat: '{topic[:50]}' ({turns} turns)")

    def _run():
        global _autochat_running, _autochat_log
        try:
            import torch
            tokenizer = _model.tokenizer
            model = _model.model
            device = next(model.parameters()).device

            conversation = [{"role": "user", "content": topic}]

            for turn in range(turns):
                messages_a = [{"role": "system", "content": system_a}] + conversation
                prompt_a = tokenizer.apply_chat_template(messages_a, tokenize=False, add_generation_prompt=True)
                inputs_a = tokenizer(prompt_a, return_tensors="pt", truncation=True, max_length=1024).to(device)
                with torch.no_grad():
                    out_a = model.generate(**inputs_a, max_new_tokens=200, do_sample=True, temperature=0.8, top_p=0.9, pad_token_id=tokenizer.pad_token_id)
                response_a = tokenizer.decode(out_a[0][inputs_a["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                conversation.append({"role": "assistant", "content": response_a})
                _autochat_log.append({"role": "Model A", "content": response_a, "turn": turn + 1})
                _log(f"   Turn {turn+1}A: {response_a[:60]}...")

                if turn < turns - 1:
                    messages_b = [{"role": "system", "content": system_b}]
                    for msg in conversation:
                        if msg["role"] == "assistant":
                            messages_b.append({"role": "user", "content": msg["content"]})
                        elif msg["role"] == "user":
                            messages_b.append({"role": "assistant", "content": msg["content"]})
                    prompt_b = tokenizer.apply_chat_template(messages_b, tokenize=False, add_generation_prompt=True)
                    inputs_b = tokenizer(prompt_b, return_tensors="pt", truncation=True, max_length=1024).to(device)
                    with torch.no_grad():
                        out_b = model.generate(**inputs_b, max_new_tokens=150, do_sample=True, temperature=0.9, top_p=0.9, pad_token_id=tokenizer.pad_token_id)
                    response_b = tokenizer.decode(out_b[0][inputs_b["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                    conversation.append({"role": "user", "content": response_b})
                    _autochat_log.append({"role": "Model B", "content": response_b, "turn": turn + 1})
                    _log(f"   Turn {turn+1}B: {response_b[:60]}...")

            _log(f"✓ Auto-chat complete: {len(_autochat_log)} messages")
        except Exception as e:
            _log(f"✗ Auto-chat error: {e}")
            _autochat_log.append({"role": "Error", "content": str(e), "turn": -1})
        finally:
            _autochat_running = False

    threading.Thread(target=_run, daemon=True).start()
    return {"status": "started", "topic": topic, "turns": turns}


@app.get("/api/arena/autochat/status")
async def autochat_status():
    return {"running": _autochat_running, "messages": _autochat_log}


@app.post("/api/arena/compare")
async def compare_prompt(body: dict):
    """Send same prompt to loaded model twice with different temperatures for comparison."""
    if _model is None:
        raise HTTPException(400, "Load a model first")

    prompt = body.get("prompt", "").strip()
    if not prompt:
        raise HTTPException(400, "prompt required")

    tokenizer = _model.tokenizer
    model = _model.model
    device = next(model.parameters()).device

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)

    results = {}
    # Model A: low temperature (precise)
    with torch.no_grad():
        out_a = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.3, top_p=0.9, pad_token_id=tokenizer.pad_token_id)
    results["response_a"] = tokenizer.decode(out_a[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    # Model B: high temperature (creative)
    with torch.no_grad():
        out_b = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tokenizer.pad_token_id)
    results["response_b"] = tokenizer.decode(out_b[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    results["config_a"] = {"temperature": 0.3, "label": "Precise (t=0.3)"}
    results["config_b"] = {"temperature": 0.9, "label": "Creative (t=0.9)"}

    return results


@app.post("/api/arena/model-vs-model")
async def model_vs_model(body: dict):
    """Two different models converse with each other.

    Model A = currently loaded model.
    Model B = loaded on-the-fly from HF (smaller model recommended).

    Body:
        model_b: str — HF model ID for the second model
        topic: str — opening message
        turns: int — number of exchanges (default 4)
    """
    if _model is None:
        raise HTTPException(400, "Load Model A first (use the Chat page)")

    model_b_id = body.get("model_b", "").strip()
    if not model_b_id:
        raise HTTPException(400, "model_b required")

    topic = body.get("topic", "Hello! What do you think about the future of AI?")
    turns = int(body.get("turns", 4))

    _log(f"🤖 Model vs Model: {_model_id} vs {model_b_id} ({turns} turns)")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Load Model B
        _log(f"   Loading Model B: {model_b_id}...")
        tok_b = AutoTokenizer.from_pretrained(model_b_id)
        if tok_b.pad_token is None:
            tok_b.pad_token = tok_b.eos_token
        model_b = AutoModelForCausalLM.from_pretrained(
            model_b_id, torch_dtype=torch.float32, low_cpu_mem_usage=True
        )
        model_b.eval()
        device = next(_model.model.parameters()).device

        tok_a = _model.tokenizer
        model_a = _model.model
        model_a.eval()

        messages_log = []
        conversation_a = []  # Model A sees this
        conversation_b = []  # Model B sees this

        # Seed: topic is the first user message to Model A
        conversation_a.append({"role": "user", "content": topic})
        messages_log.append({"role": "Human", "content": topic, "turn": 0})

        for turn in range(turns):
            # Model A responds
            prompt_a = tok_a.apply_chat_template(conversation_a, tokenize=False, add_generation_prompt=True)
            inputs_a = tok_a(prompt_a, return_tensors="pt", truncation=True, max_length=1024).to(device)
            with torch.no_grad():
                out_a = model_a.generate(**inputs_a, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tok_a.pad_token_id)
            resp_a = tok_a.decode(out_a[0][inputs_a["input_ids"].shape[1]:], skip_special_tokens=True).strip()

            conversation_a.append({"role": "assistant", "content": resp_a})
            conversation_b.append({"role": "user", "content": resp_a})
            messages_log.append({"role": "Model A", "content": resp_a, "turn": turn + 1})
            _log(f"   A[{turn+1}]: {resp_a[:50]}...")

            # Model B responds (unless last turn)
            if turn < turns - 1:
                prompt_b = tok_b.apply_chat_template(conversation_b, tokenize=False, add_generation_prompt=True)
                inputs_b = tok_b(prompt_b, return_tensors="pt", truncation=True, max_length=1024)
                with torch.no_grad():
                    out_b = model_b.generate(**inputs_b, max_new_tokens=200, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tok_b.pad_token_id)
                resp_b = tok_b.decode(out_b[0][inputs_b["input_ids"].shape[1]:], skip_special_tokens=True).strip()

                conversation_b.append({"role": "assistant", "content": resp_b})
                conversation_a.append({"role": "user", "content": resp_b})
                messages_log.append({"role": "Model B", "content": resp_b, "turn": turn + 1})
                _log(f"   B[{turn+1}]: {resp_b[:50]}...")

        # Cleanup Model B
        del model_b
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _log(f"✓ Model vs Model complete: {len(messages_log)} messages")
        return {"messages": messages_log, "model_a": _model_id, "model_b": model_b_id, "turns": turns}

    except Exception as e:
        _log(f"✗ Model vs Model error: {e}")
        raise HTTPException(500, str(e))


# ── Upload ────────────────────────────────────────────────────────────────────

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...), authorization: Optional[str] = Header(default=None)):
    _authorize_studio(authorization)
    name = f"{uuid.uuid4().hex[:8]}{Path(file.filename).suffix}"
    fpath = UPLOAD_DIR / name
    fpath.write_bytes(await file.read())
    return {"filename": file.filename, "path": str(fpath), "size": fpath.stat().st_size}


# ── Chat WebSocket ────────────────────────────────────────────────────────────

@app.websocket("/api/chat")
async def chat_ws(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_json()
            msg = data.get("message","").strip()
            history = data.get("history",[])
            sys_prompt = data.get("system_prompt","")
            temp = float(data.get("temperature",0.7))
            max_tok = int(data.get("max_tokens",512))

            if not msg:
                await ws.send_json({"type":"error","content":"Empty message"}); continue
            if _model is None:
                await ws.send_json({"type":"error","content":"No model loaded"}); continue

            _model.config.max_new_tokens = max_tok
            _model.config.temperature = temp
            norm = [{"role":m.get("role","user"),"content":m.get("content","")} for m in history if isinstance(m.get("content"),str)]
            prompt = _model.apply_chat_template(msg, norm)
            if sys_prompt.strip(): prompt = f"System: {sys_prompt}\n\n" + prompt

            await ws.send_json({"type":"start"})
            full=""; t0=time.time()
            try:
                for chunk in _model.stream(prompt):
                    full += chunk
                    await ws.send_json({"type":"chunk","content":full})
                    await asyncio.sleep(0)
                elapsed = time.time()-t0
                await ws.send_json({"type":"done","content":full,"stats":{"words":len(full.split()),"time_s":round(elapsed,1),"tok_per_s":round(len(full.split())/max(elapsed,0.1),1)}})
                _log(f"Chat: {len(full.split())}w in {elapsed:.1f}s")
            except Exception as e:
                await ws.send_json({"type":"error","content":str(e)}); _log(f"Chat error: {e}")
    except WebSocketDisconnect: pass


# ── Terminal WebSocket ────────────────────────────────────────────────────────

@app.websocket("/api/terminal")
async def terminal_ws(ws: WebSocket):
    """Bidirectional terminal: sends log stream, accepts commands."""
    await ws.accept()
    last_sent = 0
    try:
        while True:
            # Send new logs
            logs = list(_log_buffer)
            if len(logs) > last_sent:
                new_logs = logs[last_sent:]
                for line in new_logs:
                    await ws.send_json({"type":"log","content":line})
                last_sent = len(logs)

            # Check for incoming commands (non-blocking)
            try:
                data = await asyncio.wait_for(ws.receive_json(), timeout=1.0)
                cmd = data.get("command","").strip()
                if cmd:
                    _log(f"$ {cmd}")
                    try:
                        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30, cwd=os.getcwd())
                        for line in (result.stdout + result.stderr).strip().split("\n"):
                            if line: _log(line)
                    except subprocess.TimeoutExpired:
                        _log("Command timed out (30s)")
                    except Exception as e:
                        _log(f"Error: {e}")
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect: pass


# ── Runner ────────────────────────────────────────────────────────────────────

def run_server(host="0.0.0.0", port=8888):
    import uvicorn
    print(f"🍐 Little Fig Web → http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
