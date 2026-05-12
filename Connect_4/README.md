# FutureLab Connect4

FutureLab Connect4 is a local Python experiment for Connect 4 with a transformer-based world model, visual future prediction, and AI self-play.

It is designed to:

- let you play Connect 4 against an AI
- watch AI vs AI games
- train a small transformer world model from self-play
- predict future board states visually
- use predicted futures to help choose moves

## What It Does

The project includes:

- a standard Connect 4 game engine
- a board tokenizer that converts board states into transformer-friendly tokens
- a transformer world model with heads for:
  - next board prediction
  - legal move / policy prediction
  - outcome / value prediction
  - multi-step future prediction
- a transformer policy agent
- an imagination agent that evaluates candidate moves by rolling out predicted futures
- a localhost web UI with:
  - main game board
  - right-hand future prediction panel
  - top-3 candidate move display
  - policy probability bars
  - uncertainty / entropy display
  - ghost mode with translucent predicted future pieces
- a self-play data generator
- a tiny training loop that works on small GPUs
- tests for core game rules, tokenization, and model forward shapes

## Controls

- `H` = Human vs AI
- `W` = Watch AI vs AI
- `R` = Reset
- `1` = Random agent
- `2` = Transformer policy agent
- `3` = Transformer imagination agent
- `Space` = Step one move in watch mode
- `A` = Autoplay on/off
- `0` to `6` = Drop a piece in the chosen column during human play

## Dependencies

Required:

- Python 3.10 or newer
- `numpy`
- `torch`

Optional but useful:

- a CUDA-capable GPU for faster training
- WSL with your ML packages if you prefer running training there

The exact Python dependencies are listed in [requirements.txt](requirements.txt).

## Install

Create and activate your environment, then install dependencies:

```bash
pip install -r requirements.txt
```

If you are using a GPU build of PyTorch, install the CUDA-enabled wheel that matches your system before or after the requirements install.

## Run

Launch the web UI:

```bash
python play.py
```

The app starts a localhost server, usually at `http://127.0.0.1:8000`, and opens your browser automatically.

To launch directly into a human-vs-model session:

```bash
python play_vs_model.py
```

## Human vs Computer

Use `play_vs_model.py` to play against the trained transformer model.

```bash
python play_vs_model.py
```

How it works:

- You play as Player 1 by default.
- Click a column on the board or press `0` to `6` to drop a piece.
- The computer replies automatically using the transformer imagination agent.
- The right panel shows the model's predicted futures, policy probabilities, and confidence.
- If the checkpoint is missing, the AI still runs with random weights and prints a warning.

You can also switch the computer opponent from inside the web UI:

- `1` = random agent
- `2` = transformer policy agent
- `3` = transformer imagination agent

Launch directly in watch mode:

```bash
python play.py --watch
```

Run a short smoke-training pass first, then launch the web UI:

```bash
python play.py --smoke-test
```

Train the world model:

```bash
python train_world_model.py --smoke-test
python train_world_model.py
```

Run tests:

```bash
python -m unittest discover -s tests -t .
```

## Checkpoints

The default checkpoint path is:

```text
checkpoints/futurelab_connect4.pt
```

If no checkpoint exists, the AI still runs with random weights and prints a clear warning. That means the website works immediately, even before training.

## Future Ghost Mode

When the imagination agent considers a move, the UI shows:

- translucent ghost pieces for predicted future states
- `t+1`, `t+2`, and `t+3` labels
- candidate move value
- policy probability
- future prediction confidence

The visual confidence is derived from the model's prediction entropy.

## Training Notes

Training uses self-play data generated from simple baseline opponents:

- random agent
- minimax-lite agent

The defaults are intentionally small so the project can run on modest hardware:

- `d_model = 128`
- `n_layers = 4`
- `n_heads = 4`
- `context_len = 16`
- `future_steps = 3`
- `batch_size = 64`
- `max_games = 500`

For quick validation, use `--smoke-test` to train for only a few batches.

## Project Layout

- `game.py` - board rules and win detection
- `tokenizer.py` - board/action tokenization
- `model.py` - transformer world model
- `agents/` - random, minimax, transformer, and imagination agents
- `self_play.py` - self-play trajectories and dataset building
- `train_world_model.py` - training entry point
- `play.py` - web UI launcher
- `play_vs_model.py` - human-vs-model launcher
- `watch.py` - watch-mode launcher
- `web_app.py` - HTTP server and backend state machine
- `web/` - HTML, CSS, and JavaScript frontend
- `config.py` - model/runtime/training defaults
- `tests/` - unit tests

## Suggested First Run

If you want the shortest path to a working demo, run:

```bash
python play.py --smoke-test
```

That will create a tiny checkpoint if one does not exist and then open the browser UI.
