"""FastAPI Server for WrongWay Cycle Tournament Arena.

Endpoints:
- GET  /                           -> Serves the web visualizer interface
- GET  /api/bots                   -> List all detected bot files
- POST /api/upload_bot             -> Upload a .py bot file
- POST /api/tournament/start       -> Launch cycle tournament
- POST /api/tournament/pause       -> Pause tournament
- POST /api/tournament/resume      -> Resume tournament
- POST /api/tournament/stop        -> Stop tournament
- POST /api/tournament/reset       -> Reset tournament data
- GET  /api/tournament/state       -> Polling state (leaderboard, cross-table, recent matches)
- GET  /api/match/{match_id}/replay -> Turn-by-turn replay data for visual board viewer
- GET  /api/export                 -> Download full tournament result JSON
"""

import json
from pathlib import Path
import sys

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, List, Optional
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tournament.manager import (
    TournamentManager,
    get_available_bots,
    save_uploaded_bot,
)

app = FastAPI(title="WrongWay Cycle Arena", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

manager = TournamentManager()


class StartTournamentRequest(BaseModel):
    bots: List[str]
    cycles: int = 1
    time_limit: float = 0.5
    max_turns: int = 300
    workers: int = 2
    open_plies: int = 0
    record_replays: bool = True


@app.get("/")
def get_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(str(index_file))


@app.get("/api/bots")
def list_bots():
    return {"bots": get_available_bots()}


@app.post("/api/upload_bot")
async def upload_bot(file: UploadFile = File(...)):
    if not file.filename.endswith(".py"):
        raise HTTPException(status_code=400, detail="Only .py files are supported")
    try:
        content_bytes = await file.read()
        code = content_bytes.decode("utf-8")
        result = save_uploaded_bot(file.filename, code)
        return {"status": "success", "bot": result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/tournament/start")
def start_tournament(req: StartTournamentRequest):
    if len(req.bots) < 2:
        raise HTTPException(status_code=400, detail="At least 2 bots are required")
    cfg = {
        "cycles": req.cycles,
        "time_limit": req.time_limit,
        "max_turns": req.max_turns,
        "workers": req.workers,
        "open_plies": req.open_plies,
        "record_replays": req.record_replays,
    }
    res = manager.start_tournament(req.bots, cfg)
    if "error" in res:
        raise HTTPException(status_code=400, detail=res["error"])
    return res


@app.post("/api/tournament/pause")
def pause_tournament():
    res = manager.pause()
    if "error" in res:
        raise HTTPException(status_code=400, detail=res["error"])
    return res


@app.post("/api/tournament/resume")
def resume_tournament():
    res = manager.resume()
    if "error" in res:
        raise HTTPException(status_code=400, detail=res["error"])
    return res


@app.post("/api/tournament/stop")
def stop_tournament():
    return manager.stop()


@app.post("/api/tournament/reset")
def reset_tournament():
    manager.reset()
    return {"status": "reset"}


@app.get("/api/tournament/state")
def get_state():
    return manager.get_state()


@app.get("/api/match/{match_id}/replay")
def get_match_replay(match_id: int):
    replay = manager.get_replay(match_id)
    if replay is None:
        raise HTTPException(status_code=404, detail="Replay not found or not recorded")
    return {"match_id": match_id, "turns": replay}


@app.get("/api/export")
def export_tournament():
    st = manager.get_state()
    return JSONResponse(
        content=st,
        headers={"Content-Disposition": "attachment; filename=tournament_results.json"},
    )


def main():
    import argparse
    parser = argparse.ArgumentParser(description="WrongWay Tournament Server")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    args = parser.parse_args()

    print(f"\n=========================================================")
    print(f"🚀 WrongWay Cycle Tournament Server")
    print(f"👉 Mở trình duyệt tại: http://{args.host}:{args.port}")
    print(f"=========================================================\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
