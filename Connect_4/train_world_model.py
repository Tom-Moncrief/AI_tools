from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import torch
from torch import nn
from torch.utils.data import DataLoader

from agents.minimax_agent import MinimaxAgent
from agents.random_agent import RandomAgent
from config import DEFAULT_CHECKPOINT_PATH, ModelConfig, TrainConfig, get_device, set_global_seed
from game import Connect4Board
from model import TransformerWorldModel
from self_play import Connect4Dataset, build_samples, play_game
from tokenizer import BoardTokenizer


def collate_batch(batch: List[dict]) -> dict:
    return {
        "board_tokens": torch.stack([item["board_tokens"] for item in batch], dim=0),
        "action_tokens": torch.stack([item["action_tokens"] for item in batch], dim=0),
        "step_mask": torch.stack([item["step_mask"] for item in batch], dim=0),
        "target_next_board": torch.stack([item["target_next_board"] for item in batch], dim=0),
        "target_move": torch.stack([item["target_move"] for item in batch], dim=0),
        "target_value": torch.stack([item["target_value"] for item in batch], dim=0),
        "target_future": torch.stack([item["target_future"] for item in batch], dim=0),
    }


def generate_training_data(num_games: int, tokenizer: BoardTokenizer) -> list[dict]:
    random_agent = RandomAgent()
    minimax_agent = MinimaxAgent(depth=2)
    trajectories = []
    for game_idx in range(num_games):
        if game_idx % 2 == 0:
            traj = play_game(random_agent, minimax_agent)
        else:
            traj = play_game(minimax_agent, random_agent)
        trajectories.append(traj)
    return build_samples(trajectories, tokenizer, context_len=tokenizer.context_len, future_steps=3)


def train(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    smoke_test: bool = False,
    seed: int = 7,
) -> Path:
    set_global_seed(seed)
    device = get_device()
    model_config = ModelConfig()
    train_config = TrainConfig()
    tokenizer = BoardTokenizer(context_len=model_config.context_len)
    model = TransformerWorldModel(model_config).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and train_config.mixed_precision))

    num_games = train_config.smoke_games if smoke_test else min(train_config.max_games, 500)
    samples = generate_training_data(num_games, tokenizer)
    if not samples:
        raise RuntimeError("No training samples generated")
    dataset = Connect4Dataset(samples, tokenizer)
    loader = DataLoader(dataset, batch_size=train_config.batch_size, shuffle=True, collate_fn=collate_batch, drop_last=False)
    batches_to_run = train_config.smoke_batches if smoke_test else None

    for epoch in range(train_config.epochs if not smoke_test else 1):
        for batch_index, batch in enumerate(loader):
            if batches_to_run is not None and batch_index >= batches_to_run:
                break
            board_tokens = batch["board_tokens"].to(device)
            action_tokens = batch["action_tokens"].to(device)
            step_mask = batch["step_mask"].to(device)
            target_next = batch["target_next_board"].to(device)
            target_move = batch["target_move"].to(device)
            target_value = batch["target_value"].to(device)
            target_future = batch["target_future"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda" and train_config.mixed_precision)):
                output = model(board_tokens, action_tokens, step_mask=step_mask)
                next_board_loss = nn.functional.cross_entropy(output.next_board_logits.reshape(-1, 3), target_next.reshape(-1))
                policy_loss = nn.functional.cross_entropy(output.policy_logits, target_move)
                value_loss = nn.functional.mse_loss(output.value, target_value)
                future_logits = output.future_board_logits
                future_loss = 0.0
                for step in range(future_logits.shape[1]):
                    future_loss = future_loss + nn.functional.cross_entropy(
                        future_logits[:, step].reshape(-1, 3),
                        target_future[:, step].reshape(-1),
                    )
                future_loss = future_loss / future_logits.shape[1]
                loss = next_board_loss + policy_loss + 0.5 * value_loss + 0.5 * future_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            print(
                f"epoch={epoch} batch={batch_index} loss={loss.item():.4f} "
                f"board={next_board_loss.item():.4f} policy={policy_loss.item():.4f} "
                f"value={value_loss.item():.4f} future={future_loss.item():.4f}"
            )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_config.__dict__,
            "tokenizer": {"rows": tokenizer.rows, "cols": tokenizer.cols, "context_len": tokenizer.context_len},
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FutureLab Connect4 world model")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    train(checkpoint_path=args.checkpoint, smoke_test=args.smoke_test, seed=args.seed)


if __name__ == "__main__":
    main()
