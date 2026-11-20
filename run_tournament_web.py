"""Launcher for WrongWay Cycle Tournament Web Server.

Run:
    python run_tournament_web.py
    python run_tournament_web.py --port 8080 --host 0.0.0.0
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn
from tournament.server import app

def main():
    parser = argparse.ArgumentParser(description="WrongWay Cycle Tournament Web Server")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("🏆 WRONGWAY CYCLE TOURNAMENT WEB ARENA")
    print("=" * 60)
    print(f"👉 Web Interface: http://{args.host}:{args.port}")
    print("• Quy tắc điểm: Thắng +3 / Hòa +1 / Thua +0")
    print("• Hỗ trợ: Upload bot .py, đấu vòng tròn (cycle), ma trận đối đầu, replay bàn cờ")
    print("• Nhấn Ctrl+C để dừng server.")
    print("=" * 60 + "\n", flush=True)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")

if __name__ == "__main__":
    main()
