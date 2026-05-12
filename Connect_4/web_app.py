from __future__ import annotations

import json
import mimetypes
import os
import subprocess
import threading
import time
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from agents.imagination_agent import ImaginationAgent
from agents.minimax_agent import MinimaxAgent
from agents.random_agent import RandomAgent
from agents.transformer_agent import TransformerPolicyAgent
from config import DEFAULT_CHECKPOINT_PATH, ModelConfig, RuntimeConfig, get_device
from game import Connect4Game, PLAYER_ONE, PLAYER_TWO
from train_world_model import train


ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


@dataclass
class Snapshot:
    board: list[list[int]]
    current_player: int
    legal_moves: list[int]
    winner: int
    mode: str
    ai_kind: int
    autoplay: bool
    human_player: int
    turn_count: int
    status: str
    checkpoint_loaded: bool
    training: dict[str, Any]
    policy: list[float]
    value: float
    entropy: float
    candidates: list[dict[str, Any]]
    top_candidate: dict[str, Any] | None


class FutureLabWebApp:
    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
        start_mode: str = "human_vs_ai",
        start_ai_kind: int = 3,
    ) -> None:
        self.runtime = RuntimeConfig(checkpoint_path=checkpoint_path)
        self.device = get_device()
        self.model_config = ModelConfig()
        self.checkpoint_path = checkpoint_path
        self.lock = threading.RLock()
        self.game = Connect4Game()
        self.mode = start_mode
        self.ai_kind = start_ai_kind
        self.autoplay = False
        self.human_player = PLAYER_ONE
        self.board_history = [self.game.board.to_array()]
        self.action_history: list[int] = []
        self.status = "Ready"
        self.training = {"running": False, "message": "idle", "last_loss": None}
        self.policy_agent = TransformerPolicyAgent(
            checkpoint_path=checkpoint_path,
            device=self.device,
            model_config=self.model_config,
            runtime_config=self.runtime,
        )
        self.imagination_agent = ImaginationAgent(self.policy_agent)
        self.random_agent = RandomAgent()
        self.minimax_agent = MinimaxAgent(depth=2)
        self.checkpoint_loaded = checkpoint_path.exists()
        self.analysis_cache: Snapshot | None = None
        self._update_analysis_locked()

    def current_agent(self):
        if self.ai_kind == 1:
            return self.random_agent
        if self.ai_kind == 2:
            return self.policy_agent
        return self.imagination_agent

    def is_human_turn(self) -> bool:
        return self.mode == "human_vs_ai" and self.game.current_player == self.human_player

    def _encode_candidate(self, candidate) -> dict[str, Any]:
        return {
            "move": int(candidate.move),
            "value": float(candidate.value),
            "policy_prob": float(candidate.policy_prob),
            "confidence": float(candidate.confidence),
            "policy_entropy": float(candidate.policy_entropy),
            "future_boards": [np.asarray(board, dtype=np.int8).tolist() for board in candidate.future_boards],
        }

    def _update_analysis_locked(self) -> None:
        analysis = self.policy_agent.analyze(self.game.board, self.board_history, self.action_history)
        candidates = []
        if not self.game.is_done():
            candidates = self.imagination_agent.evaluate_moves(
                self.game.board,
                self.board_history,
                self.action_history,
                current_player=self.game.current_player,
            )
        policy = analysis["policy"].detach().cpu().tolist()
        encoded_candidates = [self._encode_candidate(candidate) for candidate in candidates]
        self.analysis_cache = Snapshot(
            board=self.game.board.to_array().tolist(),
            current_player=int(self.game.current_player),
            legal_moves=[int(move) for move in self.game.legal_moves()],
            winner=int(self.game.result()),
            mode=self.mode,
            ai_kind=self.ai_kind,
            autoplay=self.autoplay,
            human_player=self.human_player,
            turn_count=int(self.game.move_count),
            status=self.status,
            checkpoint_loaded=self.checkpoint_loaded,
            training=dict(self.training),
            policy=[float(v) for v in policy],
            value=float(analysis["value"].detach().cpu().item()),
            entropy=float(analysis["entropy"].detach().cpu().item()),
            candidates=encoded_candidates,
            top_candidate=encoded_candidates[0] if encoded_candidates else None,
        )

    def snapshot(self) -> Snapshot:
        with self.lock:
            if self.analysis_cache is None:
                self._update_analysis_locked()
            assert self.analysis_cache is not None
            return self.analysis_cache

    def _apply_move_locked(self, col: int) -> None:
        if self.game.is_done():
            self.status = "Game over"
            return
        if col not in self.game.legal_moves():
            raise ValueError(f"Illegal move: column {col}")
        self.game.step(col)
        self.action_history.append(col)
        self.board_history.append(self.game.board.to_array())

    def _step_ai_locked(self) -> None:
        if self.game.is_done():
            return
        agent = self.current_agent()
        move = agent.choose_move(
            self.game.board,
            board_history=self.board_history,
            action_history=self.action_history,
            current_player=self.game.current_player,
        )
        if move not in self.game.legal_moves():
            move = self.game.legal_moves()[0]
        self._apply_move_locked(move)
        if self.game.is_done():
            self.status = f"Player {self.game.result()} wins" if self.game.result() else "Draw"

    def _maybe_advance_ai_locked(self) -> None:
        if self.game.is_done():
            return
        if self.mode == "human_vs_ai":
            if not self.is_human_turn():
                self._step_ai_locked()
        elif self.mode == "watch_ai_vs_ai" or self.autoplay:
            self._step_ai_locked()

    def reset(self) -> None:
        with self.lock:
            self.game.reset()
            self.board_history = [self.game.board.to_array()]
            self.action_history = []
            self.status = "Ready"
            self._update_analysis_locked()

    def set_mode(self, mode: str) -> None:
        with self.lock:
            if mode not in {"human_vs_ai", "watch_ai_vs_ai"}:
                raise ValueError(f"Unsupported mode: {mode}")
            self.mode = mode
            self.status = "Ready"
            self.game.reset()
            self.board_history = [self.game.board.to_array()]
            self.action_history = []
            self._update_analysis_locked()

    def set_ai_kind(self, ai_kind: int) -> None:
        with self.lock:
            if ai_kind not in {1, 2, 3}:
                raise ValueError(f"Unsupported agent: {ai_kind}")
            self.ai_kind = ai_kind
            self._update_analysis_locked()

    def set_autoplay(self, enabled: bool) -> None:
        with self.lock:
            self.autoplay = bool(enabled)
            self._update_analysis_locked()

    def human_move(self, col: int) -> Snapshot:
        with self.lock:
            if not self.is_human_turn():
                raise RuntimeError("It is not the human player's turn")
            self._apply_move_locked(col)
            if not self.game.is_done() and self.mode == "human_vs_ai":
                self._step_ai_locked()
            if self.game.is_done():
                self.status = f"Player {self.game.result()} wins" if self.game.result() else "Draw"
            self._update_analysis_locked()
            return self.analysis_cache  # type: ignore[return-value]

    def tick(self) -> Snapshot:
        with self.lock:
            if self.game.is_done():
                self._update_analysis_locked()
                return self.analysis_cache  # type: ignore[return-value]
            self._maybe_advance_ai_locked()
            if self.game.is_done():
                self.status = f"Player {self.game.result()} wins" if self.game.result() else "Draw"
            self._update_analysis_locked()
            return self.analysis_cache  # type: ignore[return-value]

    def train_smoke(self) -> dict[str, Any]:
        with self.lock:
            if self.training["running"]:
                raise RuntimeError("Training is already running")
            self.training = {"running": True, "message": "training", "last_loss": None}
            self._update_analysis_locked()

        def _worker():
            try:
                path = train(checkpoint_path=self.checkpoint_path, smoke_test=True)
                with self.lock:
                    self.policy_agent.load_checkpoint(path)
                    self.imagination_agent = ImaginationAgent(self.policy_agent)
                    self.checkpoint_loaded = True
                    self.status = f"Loaded checkpoint from {path.name}"
                    self.training = {"running": False, "message": "completed", "last_loss": None}
                    self._update_analysis_locked()
            except Exception as exc:  # pragma: no cover - surfaced to UI
                with self.lock:
                    self.training = {"running": False, "message": f"error: {exc}", "last_loss": None}
                    self.status = f"Training failed: {exc}"
                    self._update_analysis_locked()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return {"ok": True, "message": "Smoke training started"}


def _start_windows_proxy_if_needed(host: str, port: int) -> None:
    if os.name != "posix" or not os.environ.get("WSL_DISTRO_NAME"):
        return
    proxy_script = ROOT_DIR / "windows_proxy.py"
    try:
        target_host = subprocess.check_output(["bash", "-lc", "hostname -I | awk '{print $1}'"], text=True).strip()
        if not target_host:
            return
        win_script = subprocess.check_output(["wslpath", "-w", str(proxy_script)], text=True).strip()
        command = (
            "Start-Process -WindowStyle Hidden -FilePath python "
            f"-ArgumentList @('-u', '{win_script}', '--listen-host', '{host}', '--listen-port', '{port}', "
            f"'--target-host', '{target_host}', '--target-port', '{port}')"
        )
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-Command", command],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return


class FutureLabHandler(BaseHTTPRequestHandler):
    server_version = "FutureLabConnect4/1.0"

    @property
    def app(self) -> FutureLabWebApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        data = json.dumps(payload, default=_json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_text(self, text: str, content_type: str = "text/plain; charset=utf-8", status: int = 200) -> None:
        data = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _serve_static(self, filename: str) -> None:
        path = WEB_DIR / filename
        if not path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._serve_static("index.html")
            return
        if parsed.path == "/app.js":
            self._serve_static("app.js")
            return
        if parsed.path == "/styles.css":
            self._serve_static("styles.css")
            return
        if parsed.path == "/api/state":
            self._send_json(self.app.snapshot().__dict__)
            return
        if parsed.path == "/api/health":
            self._send_json({"ok": True})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(body.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json({"ok": False, "error": "Invalid JSON"}, status=400)
            return

        try:
            if parsed.path == "/api/move":
                col = int(payload.get("col"))
                state = self.app.human_move(col)
                self._send_json({"ok": True, "state": state.__dict__})
                return
            if parsed.path == "/api/reset":
                self.app.reset()
                self._send_json({"ok": True, "state": self.app.snapshot().__dict__})
                return
            if parsed.path == "/api/settings":
                mode = payload.get("mode")
                ai_kind = payload.get("ai_kind")
                autoplay = payload.get("autoplay")
                if mode is not None:
                    self.app.set_mode(str(mode))
                if ai_kind is not None:
                    self.app.set_ai_kind(int(ai_kind))
                if autoplay is not None:
                    self.app.set_autoplay(bool(autoplay))
                self._send_json({"ok": True, "state": self.app.snapshot().__dict__})
                return
            if parsed.path == "/api/tick":
                state = self.app.tick()
                self._send_json({"ok": True, "state": state.__dict__})
                return
            if parsed.path == "/api/train-smoke":
                result = self.app.train_smoke()
                self._send_json(result)
                return
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


class FutureLabServer(ThreadingHTTPServer):
    def __init__(self, server_address, RequestHandlerClass, app: FutureLabWebApp):
        super().__init__(server_address, RequestHandlerClass)
        self.app = app


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    start_mode: str = "human_vs_ai",
    start_ai_kind: int = 3,
    open_browser: bool = True,
) -> None:
    app = FutureLabWebApp(
        checkpoint_path=checkpoint_path,
        start_mode=start_mode,
        start_ai_kind=start_ai_kind,
    )
    bind_host = host
    public_host = host
    if os.name == "posix" and os.environ.get("WSL_DISTRO_NAME") and host in {"127.0.0.1", "localhost"}:
        bind_host = "0.0.0.0"
        public_host = "127.0.0.1"
    server = FutureLabServer((bind_host, port), FutureLabHandler, app)
    url = f"http://{public_host}:{port}"
    print(f"[FutureLab Connect4] Serving at {url}")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[FutureLab Connect4] Shutting down")
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="FutureLab Connect4 web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--agent", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke_test:
        print("[FutureLab Connect4] Running smoke training before launch.")
        train(checkpoint_path=args.checkpoint, smoke_test=True)

    serve(
        host=args.host,
        port=args.port,
        checkpoint_path=args.checkpoint,
        start_mode="watch_ai_vs_ai" if args.watch else "human_vs_ai",
        start_ai_kind=args.agent,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
