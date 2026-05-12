from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

from config import ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT, ACTION_STAY, ACTION_UP, DEFAULT_CHECKPOINT, WorldConfig, get_device, set_seed
from controllers import BaselineController, HumanController
from world import EvoWorld


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"


def load_optional_planner(checkpoint_path: Path, seed: int):
    try:
        import torch

        from config import ModelConfig
        from model import TransformerWorldModel
        from planner import TransformerPlanner
        from tokenizer import WorldTokenizer
    except Exception:
        return None, "torch unavailable"

    if not checkpoint_path.exists():
        return None, f"checkpoint not found at {checkpoint_path}"

    device = get_device()
    payload = torch.load(checkpoint_path, map_location=device)
    model_config = ModelConfig(**payload.get("model_config", {}))
    model = TransformerWorldModel(model_config).to(device)
    state_dict = payload.get("model_state_dict", payload)
    model.load_state_dict(state_dict, strict=False)
    tokenizer = WorldTokenizer(obs_size=model_config.local_window, context_len=model_config.context_len, future_steps=model_config.future_steps)
    planner = TransformerPlanner(model, tokenizer, device=device, rollout_depth=4, rollouts_per_action=4)
    return planner, f"loaded checkpoint {checkpoint_path}"


class TrainingSession:
    def __init__(self, checkpoint_path: Path) -> None:
        self.checkpoint_path = checkpoint_path
        self.lock = threading.RLock()
        self.available = find_spec("torch") is not None
        self.thread: threading.Thread | None = None
        self.stop_event: threading.Event | None = None
        self.status: dict[str, Any] = {
            "active": False,
            "requested": False,
            "phase": "idle",
            "epoch": 0,
            "epochs": 0,
            "batch": 0,
            "batches": 0,
            "loss": None,
            "message": "idle",
            "checkpoint": str(checkpoint_path),
            "seed": None,
            "episodes": None,
            "error": None,
            "available": self.available,
        }

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.status)

    def _update(self, payload: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if payload is None:
            payload = {}
        payload = {**payload, **kwargs}
        with self.lock:
            self.status.update(payload)

    def start(self, episodes: int, epochs: int, seed: int) -> tuple[bool, str]:
        if not self.available:
            self._update(message="training unavailable: torch not installed", error="torch not installed")
            return False, "training unavailable"
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return False, "training already running"
            self.stop_event = threading.Event()
            self.status.update(
                {
                    "active": True,
                    "requested": True,
                    "phase": "queued",
                    "epoch": 0,
                    "epochs": int(epochs),
                    "batch": 0,
                    "batches": 0,
                    "loss": None,
                    "message": "starting training",
                    "seed": int(seed),
                    "episodes": int(episodes),
                    "error": None,
                    "checkpoint": str(self.checkpoint_path),
                }
            )

            def worker() -> None:
                try:
                    try:
                        from train import run_training
                    except Exception as exc:
                        self._update(active=False, requested=False, phase="error", message="training unavailable", error=str(exc))
                        return
                    self._update(phase="running", message="training in progress")
                    run_training(
                        checkpoint_path=self.checkpoint_path,
                        episodes=episodes,
                        epochs=epochs,
                        seed=seed,
                        stop_event=self.stop_event,
                        progress_callback=self._update,
                    )
                    stopped = bool(self.stop_event.is_set())
                    self._update(
                        active=False,
                        requested=False,
                        phase="stopped" if stopped else "done",
                        message="training stopped" if stopped else "training complete",
                    )
                except Exception as exc:
                    self._update(active=False, requested=False, phase="error", message="training failed", error=str(exc))
                finally:
                    with self.lock:
                        self.thread = None
                        self.stop_event = None

            self.thread = threading.Thread(target=worker, daemon=True)
            self.thread.start()
            return True, "training started"

    def stop(self) -> tuple[bool, str]:
        with self.lock:
            if self.thread is None or not self.thread.is_alive() or self.stop_event is None:
                return False, "training not running"
            self.stop_event.set()
            self.status.update(requested=False, message="stop requested", phase="stopping")
            return True, "stop requested"


class SimulationSession:
    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        seed: int = 7,
        tick_seconds: float = 0.25,
    ) -> None:
        set_seed(seed)
        self.checkpoint_path = checkpoint_path
        self.seed = seed
        self.tick_seconds = tick_seconds
        self.lock = threading.RLock()
        self.world = EvoWorld(WorldConfig(), seed=seed)
        self.baseline = BaselineController(np.random.default_rng(seed))
        self.human = HumanController()
        self.planner, self.planner_status = load_optional_planner(checkpoint_path, seed)
        self.ai_mode = "transformer" if self.planner is not None else "baseline"
        self.human_control_enabled = False
        self.autoplay = True
        self.paused = False
        self.step_requests = 0
        self.last_records: list[dict[str, Any]] = []
        self.last_message = self.planner_status
        self.histories: dict[int, list[np.ndarray]] = {}
        self.action_histories: dict[int, list[int]] = {}
        self.selected_agent_id = self.world.alive_agents()[0].agent_id if self.world.alive_agents() else None
        self.training = TrainingSession(checkpoint_path)
        self._seed_histories()

    def _seed_histories(self) -> None:
        self.histories = {}
        self.action_histories = {}
        for agent in self.world.alive_agents():
            self.histories[agent.agent_id] = [self.world.local_observation(agent)]
            self.action_histories[agent.agent_id] = []

    @staticmethod
    def _serialize_record(record: dict[str, Any] | Any) -> dict[str, Any]:
        if isinstance(record, dict):
            payload = dict(record)
        else:
            payload = dict(record.__dict__)
        for key in ("genome", "observation"):
            value = payload.get(key)
            if hasattr(value, "tolist"):
                payload[key] = value.tolist()
        return payload

    def reset(self, seed: int | None = None) -> None:
        with self.lock:
            if seed is None:
                seed = self.seed
            set_seed(seed)
            self.world = EvoWorld(WorldConfig(), seed=seed)
            self.baseline = BaselineController(np.random.default_rng(seed))
            self.human = HumanController()
            self.selected_agent_id = self.world.alive_agents()[0].agent_id if self.world.alive_agents() else None
            self.last_records = []
            self.step_requests = 0
            self._seed_histories()

    def _ensure_selected_agent(self) -> None:
        selected = self.world.agents.get(self.selected_agent_id) if self.selected_agent_id is not None else None
        if selected is not None and selected.alive:
            return
        alive = self.world.alive_agents()
        self.selected_agent_id = alive[0].agent_id if alive else None

    def _choose_action(self, agent_id: int) -> int:
        agent = self.world.agents.get(agent_id)
        if agent is None or not agent.alive:
            return ACTION_STAY
        obs_hist = self.histories.setdefault(agent_id, [self.world.local_observation(agent)])
        act_hist = self.action_histories.setdefault(agent_id, [])
        if self.human_control_enabled and agent_id == self.selected_agent_id:
            return self.human.choose_action(self.world, agent, obs_hist, act_hist)
        if self.ai_mode == "transformer" and self.planner is not None:
            try:
                result = self.planner.choose_action(self.world, agent, obs_hist, act_hist)
                return int(result.action)
            except Exception as exc:
                self.last_message = f"planner fallback: {exc}"
        return self.baseline.choose_action(self.world, agent, obs_hist, act_hist)

    def step(self) -> dict[str, Any]:
        with self.lock:
            if self.world.terminal():
                self.last_message = "episode finished"
                return self.snapshot()
            self._ensure_selected_agent()
            decisions: dict[int, int] = {}
            for agent in self.world.alive_agents():
                action = self._choose_action(agent.agent_id)
                if action not in self.world.legal_actions(agent):
                    action = ACTION_STAY
                decisions[agent.agent_id] = action
            records = self.world.step(decisions)
            self.last_records = [self._serialize_record(record) for record in records]
            for agent in self.world.alive_agents():
                self.histories.setdefault(agent.agent_id, []).append(self.world.local_observation(agent))
                self.action_histories.setdefault(agent.agent_id, [])
            for aid, action in decisions.items():
                self.action_histories.setdefault(aid, []).append(int(action))
            self._ensure_selected_agent()
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            state = self.world.snapshot(self.selected_agent_id)
            state.update(
                {
                    "selected_agent_id": self.selected_agent_id,
                    "human_control_enabled": self.human_control_enabled,
                    "autoplay": self.autoplay,
                    "paused": self.paused,
                    "ai_mode": self.ai_mode,
                    "planner_status": self.planner_status,
                    "last_message": self.last_message,
                    "last_records": self.last_records[-12:],
                    "checkpoint_path": str(self.checkpoint_path),
                    "training": self.training.snapshot(),
                }
            )
            return state

    def set_selected_agent(self, agent_id: int | None) -> None:
        with self.lock:
            if agent_id is None:
                self.selected_agent_id = None
                return
            agent = self.world.agents.get(int(agent_id))
            if agent is not None and agent.alive:
                self.selected_agent_id = agent.agent_id

    def set_human_control(self, enabled: bool) -> None:
        with self.lock:
            self.human_control_enabled = bool(enabled)

    def set_human_action(self, action: int) -> None:
        with self.lock:
            self.human.set_action(int(action))

    def set_ai_mode(self, mode: str) -> None:
        with self.lock:
            if mode in {"baseline", "transformer"}:
                if mode == "transformer" and self.planner is None:
                    self.last_message = "transformer planner unavailable; using baseline"
                    self.ai_mode = "baseline"
                else:
                    self.ai_mode = mode

    def toggle_pause(self) -> None:
        with self.lock:
            self.paused = not self.paused

    def toggle_autoplay(self) -> None:
        with self.lock:
            self.autoplay = not self.autoplay

    def request_step(self) -> None:
        with self.lock:
            self.step_requests += 1

    def start_training(self, episodes: int, epochs: int, seed: int) -> tuple[bool, str]:
        return self.training.start(episodes=episodes, epochs=epochs, seed=seed)

    def stop_training(self) -> tuple[bool, str]:
        return self.training.stop()

    def loop(self) -> None:
        while True:
            with self.lock:
                should_step = (self.autoplay and not self.paused) or self.step_requests > 0
                if self.step_requests > 0:
                    self.step_requests -= 1
            if should_step:
                self.step()
            time.sleep(self.tick_seconds if should_step else 0.05)


SESSION = SimulationSession()


class EvoWorldHandler(BaseHTTPRequestHandler):
    server_version = "EvoWorldHTTP/1.0"

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path.startswith("/?"):
            self._send_file(WEB_DIR / "index.html")
            return
        if self.path == "/api/state":
            self._send_json(SESSION.snapshot())
            return
        if self.path.startswith("/web/"):
            rel = self.path.removeprefix("/web/")
            self._send_file(WEB_DIR / rel)
            return
        if self.path == "/favicon.ico":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            payload = {}

        if self.path == "/api/reset":
            SESSION.reset(seed=int(payload.get("seed", SESSION.seed)))
            self._send_json({"ok": True, "state": SESSION.snapshot()})
            return
        if self.path == "/api/step":
            SESSION.request_step()
            self._send_json({"ok": True, "state": SESSION.snapshot()})
            return
        if self.path == "/api/toggle_pause":
            SESSION.toggle_pause()
            self._send_json({"ok": True, "paused": SESSION.paused})
            return
        if self.path == "/api/toggle_autoplay":
            SESSION.toggle_autoplay()
            self._send_json({"ok": True, "autoplay": SESSION.autoplay})
            return
        if self.path == "/api/select_agent":
            agent_id = payload.get("agent_id")
            SESSION.set_selected_agent(None if agent_id in (None, "", "null") else int(agent_id))
            self._send_json({"ok": True, "selected_agent_id": SESSION.selected_agent_id})
            return
        if self.path == "/api/human_control":
            SESSION.set_human_control(bool(payload.get("enabled", False)))
            if "action" in payload:
                SESSION.set_human_action(int(payload["action"]))
            self._send_json({"ok": True, "human_control_enabled": SESSION.human_control_enabled, "action": SESSION.human.action})
            return
        if self.path == "/api/human_action":
            SESSION.set_human_action(int(payload.get("action", ACTION_STAY)))
            self._send_json({"ok": True, "action": SESSION.human.action})
            return
        if self.path == "/api/ai_mode":
            SESSION.set_ai_mode(str(payload.get("mode", "baseline")))
            self._send_json({"ok": True, "ai_mode": SESSION.ai_mode})
            return
        if self.path == "/api/training/start":
            episodes = int(payload.get("episodes", 16))
            epochs = int(payload.get("epochs", 1))
            seed = int(payload.get("seed", SESSION.seed))
            ok, message = SESSION.start_training(episodes=episodes, epochs=epochs, seed=seed)
            self._send_json({"ok": ok, "message": message, "training": SESSION.training.snapshot()})
            return
        if self.path == "/api/training/stop":
            ok, message = SESSION.stop_training()
            self._send_json({"ok": ok, "message": message, "training": SESSION.training.snapshot()})
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), EvoWorldHandler)
    thread = threading.Thread(target=SESSION.loop, daemon=True)
    thread.start()
    print(f"EvoWorld browser app running at http://{host}:{port}")
    print(f"Checkpoint: {SESSION.checkpoint_path}")
    print(f"AI mode: {SESSION.ai_mode} ({SESSION.planner_status})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EvoWorld browser app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tick", type=float, default=0.25)
    args = parser.parse_args()
    global SESSION
    SESSION = SimulationSession(checkpoint_path=args.checkpoint, seed=args.seed, tick_seconds=args.tick)
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
