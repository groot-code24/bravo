from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel

    app = FastAPI(title="MIP Research API", version="0.2.0")

    _jobs: dict[str, dict[str, Any]] = {}
    _output_dir: str = "mip_results"

    class AnalyseRequest(BaseModel):
        model_name: str
        task_name: str
        n_examples: int = 50
        load_in_4bit: bool = False
        solver: str = "beam"
        run_sae: bool = False

    def _now_utc() -> str:
        return datetime.now(timezone.utc).isoformat()

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "version": "0.2.0", "generated_at": _now_utc()}

    @app.get("/")
    async def serve_index() -> FileResponse | HTMLResponse:
        ui_path = Path(__file__).parent.parent.parent.parent / "apps" / "research-ui" / "index.html"
        if ui_path.exists():
            return FileResponse(str(ui_path))
        return HTMLResponse("<h1>MIP Research Platform</h1><p>UI not found at apps/research-ui/index.html</p>")

    @app.get("/results")
    async def list_results() -> dict:
        out = Path(_output_dir)
        runs: list[dict] = []
        if out.exists():
            for config_file in sorted(out.glob("*/config.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                run_id = config_file.parent.name
                try:
                    cfg = json.loads(config_file.read_text())
                    runs.append({"run_id": run_id, **cfg})
                except Exception:
                    runs.append({"run_id": run_id})
            if (out / "config.json").exists():
                try:
                    cfg = json.loads((out / "config.json").read_text())
                    runs.insert(0, {"run_id": "default", **cfg})
                except Exception:
                    runs.insert(0, {"run_id": "default"})
        return {"runs": runs, "generated_at": _now_utc()}

    @app.get("/results/{run_id}")
    async def get_results(run_id: str) -> dict:
        if run_id in _jobs and _jobs[run_id].get("status") == "complete":
            return {"run_id": run_id, "status": "complete", "result": _jobs[run_id].get("result"), "generated_at": _now_utc()}

        result_dir = Path(_output_dir) if run_id == "default" else Path(_output_dir) / run_id
        if not result_dir.exists():
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

        payload: dict[str, Any] = {"run_id": run_id, "generated_at": _now_utc()}
        for fname in ["circuit", "faithfulness", "patching_heatmap", "logit_lens", "dla", "config"]:
            fpath = result_dir / f"{fname}.json"
            if fpath.exists():
                payload[fname] = json.loads(fpath.read_text())
        report_path = result_dir / "report.md"
        if report_path.exists():
            payload["report_markdown"] = report_path.read_text()
        return payload

    @app.get("/status/{run_id}")
    async def get_status(run_id: str) -> dict:
        if run_id not in _jobs:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        job = _jobs[run_id]
        return {
            "run_id": run_id,
            "status": job.get("status", "unknown"),
            "progress": job.get("progress", []),
            "error": job.get("error"),
            "generated_at": _now_utc(),
        }

    @app.post("/analyse")
    async def start_analysis(req: AnalyseRequest) -> dict:
        run_id = str(uuid.uuid4())[:8]
        _jobs[run_id] = {"status": "running", "progress": [], "result": None, "error": None}

        async def _run_pipeline() -> None:
            try:
                from mip.pipeline import InterpretabilityPipeline, PipelineConfig

                def _emit(msg: str) -> None:
                    _jobs[run_id]["progress"].append({"message": msg, "time": _now_utc()})

                _emit(f"Starting analysis: {req.model_name} / {req.task_name}")
                config = PipelineConfig(
                    model_name=req.model_name,
                    task_name=req.task_name,
                    n_examples=req.n_examples,
                    load_in_4bit=req.load_in_4bit,
                    solver=req.solver,
                    run_sae=req.run_sae,
                    output_dir=f"{_output_dir}/{run_id}",
                )
                pipeline = InterpretabilityPipeline(config)
                result = await asyncio.get_running_loop().run_in_executor(None, pipeline.run)
                _jobs[run_id]["status"] = "complete"
                _jobs[run_id]["result"] = {
                    "circuit_size": len(result.circuit.nodes),
                    "faithfulness": result.faithfulness.mean_recovery,
                    "runtime_seconds": result.runtime_seconds,
                }
                _emit("Analysis complete")
            except Exception as exc:
                _jobs[run_id]["status"] = "error"
                _jobs[run_id]["error"] = str(exc)

        asyncio.create_task(_run_pipeline())
        return {"run_id": run_id, "status": "running", "generated_at": _now_utc()}

    @app.get("/stream/{run_id}")
    async def stream_progress(run_id: str) -> StreamingResponse:
        if run_id not in _jobs:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

        async def _event_generator():
            sent_idx = 0
            total_steps = 14
            while True:
                job = _jobs.get(run_id, {})
                progress = job.get("progress", [])
                while sent_idx < len(progress):
                    msg = progress[sent_idx]
                    step_num = min(sent_idx + 1, total_steps)
                    data = json.dumps({
                        "step": step_num,
                        "total": total_steps,
                        "message": msg.get("message", ""),
                        "percent": step_num * 100 // total_steps,
                    })
                    yield f"data: {data}\n\n"
                    sent_idx += 1

                status = job.get("status", "running")
                if status in ("complete", "error"):
                    final = json.dumps({"status": status, "error": job.get("error")})
                    yield f"data: {final}\n\n"
                    break
                await asyncio.sleep(0.5)

        return StreamingResponse(_event_generator(), media_type="text/event-stream")

    def start_server(
        host: str = "0.0.0.0", port: int = 8000, output_dir: str = "mip_results"
    ) -> None:
        global _output_dir
        _output_dir = output_dir
        import uvicorn
        uvicorn.run(app, host=host, port=port)

except ImportError:
    def start_server(
        host: str = "0.0.0.0", port: int = 8000, output_dir: str = "mip_results"
    ) -> None:
        raise RuntimeError("Install fastapi and uvicorn: pip install fastapi uvicorn")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output-dir", default="mip_results")
    args = parser.parse_args()
    start_server(args.host, args.port, args.output_dir)
