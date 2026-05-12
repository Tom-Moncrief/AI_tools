from __future__ import annotations

import argparse
import threading
from pathlib import Path
from typing import Callable, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader

from config import DEFAULT_CHECKPOINT, ModelConfig, TrainConfig, WorldConfig, get_device, set_seed
from model import TransformerWorldModel
from self_play import BaselineController, EvoDataset, build_samples, collate_batch, simulate_episode
from tokenizer import WorldTokenizer
from world import EvoWorld


ProgressCallback = Callable[[dict], None]


def _emit_progress(callback: ProgressCallback | None, **payload: object) -> None:
    if callback is not None:
        callback(dict(payload))


def run_training(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    episodes: int | None = None,
    epochs: int | None = None,
    seed: int = 7,
    stop_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    set_seed(seed)
    device = get_device()
    model_config = ModelConfig()
    train_config = TrainConfig()
    world_config = WorldConfig()
    tokenizer = WorldTokenizer(obs_size=model_config.local_window, context_len=model_config.context_len, future_steps=model_config.future_steps)
    model = TransformerWorldModel(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and train_config.mixed_precision))

    episodes = episodes or train_config.episodes
    epochs = epochs or train_config.epochs

    _emit_progress(progress_callback, phase="initializing", epochs=epochs, episodes=episodes, device=device)

    stopped_early = False
    last_epoch = -1
    last_batch = -1
    last_loss = None

    for epoch in range(epochs):
        if stop_event is not None and stop_event.is_set():
            stopped_early = True
            break
        logs = []
        controller = BaselineController()
        for epi in range(episodes):
            if stop_event is not None and stop_event.is_set():
                stopped_early = True
                break
            _emit_progress(
                progress_callback,
                phase="generating rollouts",
                epoch=epoch,
                epochs=epochs,
                batch=epi + 1,
                batches=episodes,
                loss=last_loss,
            )
            logs.append(simulate_episode(world_config=world_config, seed=seed + epoch * 1000 + epi, controller=controller, max_steps=train_config.max_steps))
        if stopped_early:
            break
        samples = build_samples(logs, tokenizer)
        if not samples:
            raise RuntimeError("No training samples were generated")
        dataset = EvoDataset(samples, tokenizer)
        loader = DataLoader(dataset, batch_size=train_config.batch_size, shuffle=True, collate_fn=collate_batch)

        model.train()
        for batch_idx, batch in enumerate(loader):
            if stop_event is not None and stop_event.is_set():
                stopped_early = True
                break
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=(device == "cuda" and train_config.mixed_precision)):
                output = model(batch["observations"], batch["actions"], batch["genome"], step_mask=batch["step_mask"])
                next_obs_loss = nn.functional.cross_entropy(output.next_obs_logits.reshape(-1, model_config.obs_vocab), batch["target_next_obs"].reshape(-1))
                policy_loss = nn.functional.cross_entropy(output.policy_logits, batch["target_action"])
                value_loss = nn.functional.mse_loss(output.value, batch["target_value"])
                future_loss = 0.0
                for step in range(model_config.future_steps):
                    future_loss = future_loss + nn.functional.cross_entropy(
                        output.future_obs_logits[:, step].reshape(-1, model_config.obs_vocab),
                        batch["target_future"][:, step].reshape(-1),
                    )
                future_loss = future_loss / model_config.future_steps
                loss = next_obs_loss + policy_loss + 0.5 * value_loss + 0.5 * future_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            last_epoch = epoch
            last_batch = batch_idx
            last_loss = float(loss.item())
            print(
                f"epoch={epoch} batch={batch_idx} loss={loss.item():.4f} "
                f"next={next_obs_loss.item():.4f} policy={policy_loss.item():.4f} "
                f"value={value_loss.item():.4f} future={future_loss.item():.4f}"
            )
            _emit_progress(
                progress_callback,
                phase="training",
                epoch=epoch,
                epochs=epochs,
                batch=batch_idx,
                batches=len(loader),
                loss=float(loss.item()),
            )
        if stopped_early:
            break
        _emit_progress(progress_callback, phase="epoch_complete", epoch=epoch, epochs=epochs, batch=last_batch, batches=len(loader), loss=last_loss)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_config.__dict__,
            "world_config": world_config.__dict__,
        },
        checkpoint_path,
    )
    _emit_progress(
        progress_callback,
        phase="stopped" if stopped_early else "done",
        epoch=last_epoch,
        batch=last_batch,
        loss=last_loss,
        checkpoint=str(checkpoint_path),
        stopped=stopped_early,
    )
    print(f"Saved checkpoint to {checkpoint_path}")
    return checkpoint_path


def train(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    episodes: int | None = None,
    epochs: int | None = None,
    seed: int = 7,
) -> Path:
    return run_training(checkpoint_path=checkpoint_path, episodes=episodes, epochs=epochs, seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EvoWorld transformer")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    train(checkpoint_path=args.checkpoint, episodes=args.episodes, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
