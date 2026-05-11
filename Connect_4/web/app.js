const COLS = 7;
const ROWS = 6;

const state = {
  board: Array.from({ length: ROWS }, () => Array(COLS).fill(0)),
  candidates: [],
  policy: Array(COLS).fill(1 / COLS),
  selectedAgent: 3,
  mode: "human_vs_ai",
  autoplay: false,
  currentPlayer: 1,
  legalMoves: [],
  winner: 0,
};

const boardEl = document.getElementById("board");
const ghostsEl = document.getElementById("ghosts");
const hoverColumnEl = document.getElementById("hoverColumn");

const subtitleEl = document.getElementById("subtitle");
const statusLineEl = document.getElementById("status-line");
const entropyLabelEl = document.getElementById("entropyLabel");
const valueLabelEl = document.getElementById("valueLabel");
const modeLabelEl = document.getElementById("modeLabel");
const agentLabelEl = document.getElementById("agentLabel");
const playerLabelEl = document.getElementById("playerLabel");
const turnLabelEl = document.getElementById("turnLabel");
const winnerLabelEl = document.getElementById("winnerLabel");
const checkpointLabelEl = document.getElementById("checkpointLabel");
const policyBarsEl = document.getElementById("policyBars");
const candidateListEl = document.getElementById("candidateList");

const moveNames = {
  1: "Random agent",
  2: "Transformer policy",
  3: "Transformer imagination",
};

function cellClass(value) {
  if (value === 1) return "piece red";
  if (value === 2) return "piece blue";
  return "";
}

function miniCellClass(value) {
  if (value === 1) return "mini-cell red";
  if (value === 2) return "mini-cell blue";
  return "mini-cell";
}

function buildBoardGrid() {
  boardEl.innerHTML = "";
  for (let row = 0; row < ROWS; row += 1) {
    for (let col = 0; col < COLS; col += 1) {
      const cell = document.createElement("div");
      cell.className = "cell";
      cell.dataset.row = String(row);
      cell.dataset.col = String(col);
      cell.addEventListener("click", () => {
        if (state.legalMoves.includes(col)) {
          postJSON("/api/move", { col }).then(refreshState);
        }
      });
      cell.addEventListener("mouseenter", () => {
        hoverColumnEl.style.left = `${(col * 100) / COLS}%`;
        hoverColumnEl.style.opacity = "1";
      });
      boardEl.appendChild(cell);
    }
  }
  const boardWrap = document.querySelector(".board-wrap");
  boardWrap.addEventListener("mouseleave", () => {
    hoverColumnEl.style.opacity = "0";
  });
}

function renderBoard(board) {
  const cells = [...boardEl.querySelectorAll(".cell")];
  cells.forEach((cell) => {
    const row = Number(cell.dataset.row);
    const col = Number(cell.dataset.col);
    const existing = cell.querySelector(".piece");
    if (existing) existing.remove();
    const value = board[row][col];
    if (value) {
      const piece = document.createElement("div");
      piece.className = cellClass(value);
      cell.appendChild(piece);
    }
  });
}

function renderPolicyBars(policy, legalMoves) {
  policyBarsEl.innerHTML = "";
  const max = Math.max(...policy, 1e-6);
  for (let i = 0; i < COLS; i += 1) {
    const row = document.createElement("div");
    row.className = "policy-row";
    const label = document.createElement("div");
    label.textContent = String(i);
    label.style.color = legalMoves.includes(i) ? "var(--text)" : "var(--muted)";

    const track = document.createElement("div");
    track.className = "policy-track";
    const fill = document.createElement("div");
    fill.className = "policy-fill";
    fill.style.width = `${(policy[i] / max) * 100}%`;
    fill.style.opacity = legalMoves.includes(i) ? "1" : "0.25";
    track.appendChild(fill);

    const pct = document.createElement("div");
    pct.textContent = `${policy[i].toFixed(2)}`;
    pct.style.textAlign = "right";
    pct.style.color = legalMoves.includes(i) ? "var(--text)" : "var(--muted)";

    row.append(label, track, pct);
    policyBarsEl.appendChild(row);
  }
}

function renderCandidate(card, index) {
  const wrapper = document.createElement("article");
  wrapper.className = "candidate-card";

  const top = document.createElement("div");
  top.className = "candidate-top";
  const title = document.createElement("strong");
  title.textContent = `Move ${card.move}`;
  const badge = document.createElement("span");
  badge.textContent = `t+1..t+3`;
  top.append(title, badge);

  const meta = document.createElement("div");
  meta.className = "candidate-meta";
  meta.innerHTML = `
    <span>value ${card.value.toFixed(2)}</span>
    <span>policy ${card.policy_prob.toFixed(2)}</span>
    <span>confidence ${card.confidence.toFixed(2)}</span>
  `;

  const seq = document.createElement("div");
  seq.className = "mini-seq";
  card.future_boards.slice(0, 3).forEach((board, stepIdx) => {
    const mini = document.createElement("div");
    mini.className = "mini-board";
    mini.title = `t+${stepIdx + 1}`;
    board.forEach((row) => {
      row.forEach((value) => {
        const cell = document.createElement("div");
        cell.className = miniCellClass(value);
        mini.appendChild(cell);
      });
    });
    seq.appendChild(mini);
  });

  wrapper.append(top, meta, seq);
  return wrapper;
}

function renderCandidates(candidates) {
  candidateListEl.innerHTML = "";
  if (!candidates.length) {
    const empty = document.createElement("p");
    empty.style.color = "var(--muted)";
    empty.textContent = "No candidate futures available.";
    candidateListEl.appendChild(empty);
    return;
  }
  candidates.slice(0, 3).forEach((card, index) => {
    candidateListEl.appendChild(renderCandidate(card, index));
  });
}

function renderGhosts(candidates) {
  ghostsEl.innerHTML = "";
  const candidate = candidates[0];
  if (!candidate) return;
  candidate.future_boards.slice(0, 3).forEach((board, stepIdx) => {
    const layer = document.createElement("div");
    layer.className = "ghost-layer";
    const label = document.createElement("div");
    label.className = "ghost-label";
    label.textContent = `t+${stepIdx + 1}`;
    layer.appendChild(label);
    const confidence = Math.max(0.08, Math.min(1, candidate.confidence));
    board.forEach((row, rowIdx) => {
      row.forEach((value, colIdx) => {
        if (!value) return;
        const piece = document.createElement("div");
        piece.className = value === 1 ? "ghost-piece red" : "ghost-piece blue";
        piece.style.left = `calc(${(colIdx * 100) / COLS}% + 1.7%)`;
        piece.style.top = `calc(${(rowIdx * 100) / ROWS}% + 1.7%)`;
        piece.style.width = `calc(${100 / COLS}% - 3.4%)`;
        piece.style.height = `calc(${100 / ROWS}% - 3.4%)`;
        piece.style.opacity = `${0.12 + 0.22 * confidence}`;
        layer.appendChild(piece);
      });
    });
    ghostsEl.appendChild(layer);
  });
}

function updateStats(snapshot) {
  subtitleEl.textContent = snapshot.status;
  statusLineEl.textContent = snapshot.status || "Ready.";
  entropyLabelEl.textContent = `entropy ${snapshot.entropy.toFixed(3)}`;
  valueLabelEl.textContent = `value ${snapshot.value.toFixed(3)}`;
  modeLabelEl.textContent = snapshot.mode;
  agentLabelEl.textContent = moveNames[snapshot.ai_kind] || String(snapshot.ai_kind);
  playerLabelEl.textContent = snapshot.current_player === 1 ? "Player 1" : "Player 2";
  turnLabelEl.textContent = String(snapshot.turn_count);
  winnerLabelEl.textContent = snapshot.winner === 0
    ? (snapshot.legal_moves.length ? "None" : "Draw")
    : `Player ${snapshot.winner}`;
  checkpointLabelEl.textContent = snapshot.checkpoint_loaded ? "Loaded" : "Random weights";

  document.querySelectorAll("[data-mode]").forEach((button) => {
    button.classList.toggle("selected", button.dataset.mode === snapshot.mode);
  });
  document.querySelectorAll("[data-agent]").forEach((button) => {
    button.classList.toggle("selected", Number(button.dataset.agent) === snapshot.ai_kind);
  });
  document.querySelector("[data-action='toggle-autoplay']").classList.toggle("selected", snapshot.autoplay);
}

function renderSnapshot(snapshot) {
  state.board = snapshot.board;
  state.candidates = snapshot.candidates || [];
  state.policy = snapshot.policy || Array(COLS).fill(1 / COLS);
  state.selectedAgent = snapshot.ai_kind;
  state.mode = snapshot.mode;
  state.autoplay = snapshot.autoplay;
  state.currentPlayer = snapshot.current_player;
  state.legalMoves = snapshot.legal_moves || [];
  state.winner = snapshot.winner;

  renderBoard(snapshot.board);
  renderPolicyBars(state.policy, state.legalMoves);
  renderCandidates(state.candidates);
  renderGhosts(state.candidates);
  updateStats(snapshot);
}

async function postJSON(path, payload = {}) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const error = await response.text();
    throw new Error(error || response.statusText);
  }
  return response.json();
}

async function refreshState() {
  const response = await fetch("/api/state", { cache: "no-store" });
  const snapshot = await response.json();
  renderSnapshot(snapshot);
  return snapshot;
}

function bindControls() {
  document.querySelectorAll("[data-mode]").forEach((button) => {
    button.addEventListener("click", async () => {
      await postJSON("/api/settings", { mode: button.dataset.mode });
      await refreshState();
    });
  });

  document.querySelectorAll("[data-agent]").forEach((button) => {
    button.addEventListener("click", async () => {
      await postJSON("/api/settings", { ai_kind: Number(button.dataset.agent) });
      await refreshState();
    });
  });

  document.querySelector("[data-action='reset']").addEventListener("click", async () => {
    await postJSON("/api/reset");
    await refreshState();
  });

  document.querySelector("[data-action='toggle-autoplay']").addEventListener("click", async () => {
    await postJSON("/api/settings", { autoplay: !state.autoplay });
    await refreshState();
  });

  document.querySelector("[data-action='smoke-train']").addEventListener("click", async () => {
    await postJSON("/api/train-smoke");
    await refreshState();
  });

  document.addEventListener("keydown", async (event) => {
    const key = event.key.toLowerCase();
    if (key === "h") {
      await postJSON("/api/settings", { mode: "human_vs_ai" });
      await refreshState();
    } else if (key === "w") {
      await postJSON("/api/settings", { mode: "watch_ai_vs_ai" });
      await refreshState();
    } else if (key === "r") {
      await postJSON("/api/reset");
      await refreshState();
    } else if (key === "a") {
      await postJSON("/api/settings", { autoplay: !state.autoplay });
      await refreshState();
    } else if (key === "1" || key === "2" || key === "3") {
      await postJSON("/api/settings", { ai_kind: Number(key) });
      await refreshState();
    } else if (key === " ") {
      await postJSON("/api/tick");
      await refreshState();
    } else if (/[0-6]/.test(key)) {
      const col = Number(key);
      if (state.mode === "human_vs_ai" && state.legalMoves.includes(col)) {
        await postJSON("/api/move", { col });
        await refreshState();
      }
    }
  });
}

async function startLoop() {
  await refreshState();
  let busy = false;
  setInterval(async () => {
    if (busy) return;
    busy = true;
    if (state.winner !== 0) return;
    try {
      if (state.autoplay) {
        await postJSON("/api/tick");
        await refreshState();
      } else if (state.mode === "human_vs_ai" && state.currentPlayer !== 1) {
        await postJSON("/api/tick");
        await refreshState();
      }
    } finally {
      busy = false;
    }
  }, 300);
}

buildBoardGrid();
bindControls();
startLoop().catch((error) => {
  console.error(error);
  statusLineEl.textContent = `Error: ${error.message}`;
});
