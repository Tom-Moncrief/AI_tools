# EvoWorld

EvoWorld is a small artificial-life simulation with:

- hundreds of tiny agents
- heritable genomes
- a transformer world model
- Monte Carlo future planning
- food gathering, movement, and reproduction
- training from self-play style rollouts
- inference that runs the world with a trained planner
- a browser-based visual lab
- lineage tracking and evolution metrics
- a human-controlled debug agent
- an interactable cartoon globe with continents, oceans, trails, and social links
- visible cooperation links between nearby agents
- a relationship graph panel showing cooperative ties over time
- animated trails plus birth and death pulses in the canvas view

## What it is for

The project is a research playground for:

- emergent behavior
- self-organization
- evolutionary dynamics
- tiny transformer brains
- future prediction
- Monte Carlo planning

## Requirements

- Python 3.10+
- `numpy`
- `torch`

Install with:

```bash
pip install -r requirements.txt
```

If you want the browser UI to train or use the transformer planner, run `web_app.py` from an environment with `torch` installed. On this machine that usually means the WSL `rapids-26.02` environment, not a plain Windows Python environment.

## Train

Train the transformer world model on simulated episodes:

```bash
python train.py
```

Useful flags:

```bash
python train.py --episodes 32 --epochs 3
```

The script will:

- simulate episodes using baseline controllers
- record observations, actions, and genomes
- train the transformer to predict:
  - next local observations
  - policy
  - value
  - future observations
- save a checkpoint to `checkpoints/evoworld.pt`

## Inference

Run the simulation with the trained planner:

```bash
python infer.py
```

Useful flags:

```bash
python infer.py --steps 300 --delay 0.05
```

The inference runner will:

- load the checkpoint if it exists
- use the transformer planner to choose actions
- run Monte Carlo rollouts in model-predicted futures
- print the world as ASCII in the terminal

## Browser visualization

Launch the local website:

```bash
python web_app.py
```

Useful flags:

```bash
python web_app.py --host 127.0.0.1 --port 8000
python web_app.py --checkpoint checkpoints/evoworld.pt
```

Open the site in your browser at:

```text
http://127.0.0.1:8000
```

The browser UI includes:

- a full-screen cartoon globe view with oceans and procedural continents
- translucent overlay panels for controls, training, metrics, lineages, and relationships
- drag-to-rotate and scroll-to-zoom globe controls
- pause, autoplay, reset, and single-step controls
- agent selection by clicking a creature
- a human-control toggle with arrow-key movement
- start and stop training controls
- a selected-agent inspection panel
- population metrics
- lineage summaries
- visible cooperation and interaction links
- animated movement trails plus birth and death pulses
- transformer AI mode when a checkpoint is available

Keyboard shortcuts:

- `Mouse drag` rotates the globe
- `Mouse wheel` zooms the globe
- `Arrow keys` set the manual action
- `Space` makes the agent stay still
- `H` toggles human control
- `P` pauses or resumes simulation
- `A` toggles autoplay
- `S` steps one tick
- `R` resets the world

Training controls:

- set `Episodes`, `Epochs`, and `Seed`
- click `Start training` to launch a background training job
- click `Stop training` to request a clean stop
- the status line shows the current phase, epoch, batch, and loss
- if the button says `Training unavailable`, restart the web server inside an environment that has PyTorch installed

When a checkpoint exists and `torch` is available, the browser can use the transformer planner for AI-controlled agents. If not, it falls back to the baseline evolutionary controller and still runs normally.

## Agent design

Each agent has:

- energy
- age
- genome traits
- local observation history

The genome influences:

- curiosity
- aggression
- reproduction drive
- mutation rate
- exploration temperature

The transformer policy sees:

- recent local observations
- recent actions
- genome conditioning tokens

## Evolution metrics and lineage

Each agent now tracks:

- parent id
- generation
- root lineage id
- birth step
- death step

The world can report:

- population size
- births and deaths
- average energy and age
- average generation
- genetic diversity
- top lineages ranked by survival

## Project files

- `world.py` - grid world and agent dynamics
- `genes.py` - heritable genome definition
- `controllers.py` - baseline and human controllers
- `tokenizer.py` - observation/action encoding
- `model.py` - transformer world model
- `planner.py` - Monte Carlo transformer planner
- `self_play.py` - episode generation and dataset building
- `train.py` - training entry point
- `infer.py` - inference / simulation runner
- `web_app.py` - local browser visualization server
- `web/` - frontend assets for the browser app

## Next step

If you want, the next upgrade would be a true WebGL/3D option, but the current canvas renderer is intentionally tuned to stay responsive and readable on a laptop.
