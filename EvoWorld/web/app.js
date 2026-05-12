const state = {
  snapshot: null,
  canvas: null,
  ctx: null,
  dpr: Math.max(1, window.devicePixelRatio || 1),
  resizePending: false,
  globe: {
    yaw: -0.55,
    pitch: -0.18,
    zoom: 1,
    dragging: false,
    dragMoved: false,
    lastX: 0,
    lastY: 0,
    lastRender: null,
  },
};

async function api(path, method = "GET", payload = null) {
  const options = { method, headers: {} };
  if (payload !== null) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.message || data.error || `Request failed: ${response.status}`);
  }
  return data;
}

function fmt(n, digits = 2) {
  if (typeof n !== "number" || Number.isNaN(n)) return "-";
  return n.toFixed(digits);
}

function colorForRoot(rootId) {
  const hue = (Number(rootId) * 47) % 360;
  return `hsl(${hue} 82% 64%)`;
}

function hslToRgb(hslString) {
  const match = hslString.match(/^hsl\(([\d.]+)\s+([\d.]+)%\s+([\d.]+)%\)$/i);
  if (!match) {
    return { r: 100, g: 180, b: 255 };
  }
  let h = Number(match[1]) % 360;
  const s = Number(match[2]) / 100;
  const l = Number(match[3]) / 100;
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs((h / 60) % 2 - 1));
  const m = l - c / 2;
  let r1 = 0;
  let g1 = 0;
  let b1 = 0;
  if (h < 60) {
    r1 = c; g1 = x; b1 = 0;
  } else if (h < 120) {
    r1 = x; g1 = c; b1 = 0;
  } else if (h < 180) {
    r1 = 0; g1 = c; b1 = x;
  } else if (h < 240) {
    r1 = 0; g1 = x; b1 = c;
  } else if (h < 300) {
    r1 = x; g1 = 0; b1 = c;
  } else {
    r1 = c; g1 = 0; b1 = x;
  }
  return {
    r: Math.round((r1 + m) * 255),
    g: Math.round((g1 + m) * 255),
    b: Math.round((b1 + m) * 255),
  };
}

function renderMetrics(metrics) {
  const grid = document.getElementById("metricsGrid");
  const items = [
    ["Step", metrics.step_count],
    ["Population", metrics.population],
    ["Food", metrics.food],
    ["Births", metrics.births],
    ["Deaths", metrics.deaths],
    ["Avg energy", fmt(metrics.avg_energy)],
    ["Avg age", fmt(metrics.avg_age)],
    ["Avg generation", fmt(metrics.avg_generation)],
    ["Coop out", fmt(metrics.avg_cooperation_given)],
    ["Coop in", fmt(metrics.avg_cooperation_received)],
    ["Diversity", fmt(metrics.genetic_diversity, 4)],
    ["Density", fmt(metrics.population_density, 4)],
  ];
  grid.innerHTML = items.map(([label, value]) => `
    <div class="metric">
      <div class="label">${label}</div>
      <div class="value">${value}</div>
    </div>
  `).join("");
}

function renderAgentCard(agent) {
  const card = document.getElementById("agentCard");
  const summary = document.getElementById("selectedSummary");
  if (!agent) {
    summary.textContent = "No agent selected.";
    card.innerHTML = `<div class="hint">Select an agent on the canvas to inspect its genome, social ties, and lineage.</div>`;
    return;
  }
  summary.textContent = `Agent ${agent.agent_id} - generation ${agent.generation} - root ${agent.root_id}`;
  const traits = [
    ["Energy", fmt(agent.energy)],
    ["Age", agent.age],
    ["Alive", agent.alive ? "Yes" : "No"],
    ["Parent", agent.parent_id ?? "None"],
    ["Birth step", agent.birth_step],
    ["Death step", agent.death_step ?? "-"],
    ["Births", agent.births],
    ["Food eaten", agent.food_eaten],
    ["Travel", agent.distance_travelled],
    ["Coop given", fmt(agent.cooperation_given)],
    ["Coop recv", fmt(agent.cooperation_received)],
    ["Encounters", agent.encounters],
  ];
  const genomeNames = [
    "vision",
    "curiosity",
    "aggression",
    "sociality",
    "repro drive",
    "memory",
    "mutation",
    "explore temp",
  ];
  const interactions = (state.snapshot?.interaction_links || [])
    .filter((link) => link.source_id === agent.agent_id || link.target_id === agent.agent_id)
    .slice(0, 5);
  const recentInteractions = (state.snapshot?.recent_interactions || [])
    .filter((event) => event.source_id === agent.agent_id || event.target_id === agent.agent_id)
    .slice(0, 5);
  card.innerHTML = `
    <div class="title">Agent ${agent.agent_id}</div>
    <div class="trait-grid">
      ${traits.map(([name, value]) => `<div class="trait"><div class="name">${name}</div><div class="value">${value}</div></div>`).join("")}
    </div>
    <div class="trait-grid">
      ${genomeNames.map((name, i) => `<div class="trait"><div class="name">${name}</div><div class="value">${fmt(agent.genome[i], 3)}</div></div>`).join("")}
    </div>
    <div class="interaction-feed">
      <div class="feed-title">Nearby interactions</div>
      ${
        interactions.length
          ? interactions
              .map((link) => {
                const other = link.source_id === agent.agent_id ? link.target_id : link.source_id;
                return `<div class="feed-item">Linked with ${other} - dist ${link.distance} - affinity ${fmt(link.affinity, 2)}${link.same_lineage ? " - same lineage" : ""}</div>`;
              })
              .join("")
          : `<div class="feed-empty">No close interaction links right now.</div>`
      }
      <div class="feed-title">Recent events</div>
      ${
        recentInteractions.length
          ? recentInteractions
              .map((event) => `<div class="feed-item">${event.kind} with ${event.source_id === agent.agent_id ? event.target_id : event.source_id} - ${fmt(event.amount, 2)} energy</div>`)
              .join("")
          : `<div class="feed-empty">No recent cooperation events yet.</div>`
      }
    </div>
  `;
}

function renderLineages(lineages) {
  const list = document.getElementById("lineageList");
  if (!lineages.length) {
    list.innerHTML = `<div class="hint">No lineage data yet.</div>`;
    return;
  }
  const maxAlive = Math.max(...lineages.map((item) => item.alive || 0), 1);
  list.innerHTML = lineages.slice(0, 8).map((lineage) => `
    <div class="lineage-item">
      <div class="lineage-meta">
        <strong>Root ${lineage.root_id}</strong>
        <span>${lineage.alive} alive - ${lineage.size} total</span>
      </div>
      <div class="lineage-meta">
        <span>Births ${lineage.births}</span>
        <span>Max gen ${lineage.max_generation}</span>
      </div>
      <div class="bar"><span style="width:${Math.max(6, (lineage.alive / maxAlive) * 100)}%; background:${colorForRoot(lineage.root_id)}"></span></div>
    </div>
  `).join("");
}

function renderRelationships(relations, snapshot) {
  const graph = document.getElementById("relationshipGraph");
  const list = document.getElementById("relationshipList");
  if (!graph || !list) return;
  const width = 480;
  const height = 360;
  graph.setAttribute("viewBox", `0 0 ${width} ${height}`);
  graph.innerHTML = "";
  if (!relations.length) {
    graph.innerHTML = `<text x="240" y="180" fill="rgba(231,238,252,0.7)" text-anchor="middle" font-size="14">No cooperation links yet.</text>`;
    list.innerHTML = `<div class="hint">The relationship graph will fill in as agents interact.</div>`;
    return;
  }
  const nodes = new Map();
  const selectedId = snapshot?.selected_agent_id ?? null;
  const ids = new Set();
  relations.forEach((rel) => {
    ids.add(rel.source_id);
    ids.add(rel.target_id);
  });
  const idsArr = [...ids];
  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) * 0.34;
  idsArr.forEach((id, index) => {
    const angle = (index / Math.max(idsArr.length, 1)) * Math.PI * 2 - Math.PI / 2;
    nodes.set(id, {
      x: cx + Math.cos(angle) * radius,
      y: cy + Math.sin(angle) * radius,
    });
  });
  const maxCoop = Math.max(...relations.map((rel) => rel.cooperation), 1);
  relations.slice(0, 14).forEach((rel) => {
    const a = nodes.get(rel.source_id);
    const b = nodes.get(rel.target_id);
    if (!a || !b) return;
    const stroke = rel.same_lineage ? "rgba(255, 209, 102, 0.85)" : "rgba(121, 215, 255, 0.65)";
    const widthPx = Math.max(1.5, (rel.cooperation / maxCoop) * 9);
    const midX = (a.x + b.x) / 2;
    const midY = (a.y + b.y) / 2;
    const curvature = rel.same_lineage ? -30 : 24;
    graph.insertAdjacentHTML(
      "beforeend",
      `<path d="M ${a.x.toFixed(1)} ${a.y.toFixed(1)} Q ${midX.toFixed(1)} ${(midY + curvature).toFixed(1)} ${b.x.toFixed(1)} ${b.y.toFixed(1)}"
         fill="none" stroke="${stroke}" stroke-width="${widthPx.toFixed(1)}" stroke-linecap="round" opacity="${Math.min(1, 0.25 + rel.cooperation / maxCoop)}" />`
    );
  });
  idsArr.forEach((id) => {
    const pos = nodes.get(id);
    const isSelected = id === selectedId;
    const agent = snapshot?.agents?.find((item) => item.agent_id === id);
    const color = colorForRoot(agent?.root_id ?? id);
    graph.insertAdjacentHTML(
      "beforeend",
      `<circle cx="${pos.x.toFixed(1)}" cy="${pos.y.toFixed(1)}" r="${isSelected ? 15 : 11}" fill="${color}" stroke="${isSelected ? '#ffd166' : 'rgba(255,255,255,0.18)'}" stroke-width="${isSelected ? 4 : 2}" />`
    );
    graph.insertAdjacentHTML(
      "beforeend",
      `<text x="${pos.x.toFixed(1)}" y="${(pos.y + 4).toFixed(1)}" text-anchor="middle" font-size="11" fill="rgba(8,12,18,0.95)" font-weight="700">${id}</text>`
    );
  });

  list.innerHTML = relations.slice(0, 8).map((rel) => `
    <div class="relation-item">
      <div class="top">
        <strong>${rel.source_id} - ${rel.target_id}</strong>
        <span>${fmt(rel.cooperation, 2)} cooperation</span>
      </div>
      <div class="meta">${rel.events} events - last step ${rel.last_step}${rel.same_lineage ? " - same lineage" : ""}</div>
    </div>
  `).join("");
}

function ensureCanvasSize() {
  const canvas = state.canvas;
  if (!canvas || !state.snapshot) return;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(100, Math.floor(rect.width * state.dpr));
  const height = Math.max(100, Math.floor(rect.height * state.dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

function drawAgentTrail(ctx, agent, cell) {
  if (!agent.trail || agent.trail.length < 2) return;
  const rootColor = colorForRoot(agent.root_id);
  const rgb = hslToRgb(rootColor);
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (let i = 1; i < agent.trail.length; i += 1) {
    const prev = agent.trail[i - 1];
    const curr = agent.trail[i];
    const t = i / agent.trail.length;
    ctx.strokeStyle = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${0.05 + t * 0.25})`;
    ctx.lineWidth = Math.max(1, cell * (0.03 + t * 0.05));
    ctx.beginPath();
    ctx.moveTo(prev[0] * cell + cell / 2, prev[1] * cell + cell / 2);
    ctx.lineTo(curr[0] * cell + cell / 2, curr[1] * cell + cell / 2);
    ctx.stroke();
  }
  ctx.restore();
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function terrainScore(x, y, worldW, worldH) {
  const lon = (x / worldW) * Math.PI * 2;
  const lat = (y / worldH) * Math.PI;
  return (
    Math.sin(lon * 1.6 + Math.cos(lat * 2.4) * 1.2) +
    Math.sin(lon * 3.1 - lat * 1.7) * 0.55 +
    Math.cos(lon * 0.9 + lat * 3.4) * 0.7
  );
}

function cellToSphere(x, y, snapshot) {
  const lon = ((x + 0.5) / snapshot.width) * Math.PI * 2 - Math.PI;
  const lat = Math.PI / 2 - ((y + 0.5) / snapshot.height) * Math.PI;
  const cosLat = Math.cos(lat);
  return {
    x: cosLat * Math.sin(lon),
    y: Math.sin(lat),
    z: cosLat * Math.cos(lon),
  };
}

function rotateSphere(point) {
  const yaw = state.globe.yaw;
  const pitch = state.globe.pitch;
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);
  const x1 = point.x * cosY + point.z * sinY;
  const z1 = -point.x * sinY + point.z * cosY;
  const y2 = point.y * cosP - z1 * sinP;
  const z2 = point.y * sinP + z1 * cosP;
  return { x: x1, y: y2, z: z2 };
}

function projectCell(x, y, snapshot, layout) {
  const rotated = rotateSphere(cellToSphere(x, y, snapshot));
  if (rotated.z <= -0.05) return null;
  return {
    x: layout.cx + rotated.x * layout.radius,
    y: layout.cy - rotated.y * layout.radius,
    z: rotated.z,
    scale: 0.58 + Math.max(0, rotated.z) * 0.58,
  };
}

function inverseProject(clientX, clientY, rect, snapshot, layoutCss) {
  const nx = (clientX - rect.left - layoutCss.cx) / layoutCss.radius;
  const ny = -((clientY - rect.top - layoutCss.cy) / layoutCss.radius);
  const dist2 = nx * nx + ny * ny;
  if (dist2 > 1) return null;
  const z = Math.sqrt(Math.max(0, 1 - dist2));
  const pitch = state.globe.pitch;
  const yaw = state.globe.yaw;
  const cosP = Math.cos(-pitch);
  const sinP = Math.sin(-pitch);
  const y1 = ny * cosP - z * sinP;
  const z1 = ny * sinP + z * cosP;
  const cosY = Math.cos(-yaw);
  const sinY = Math.sin(-yaw);
  const x0 = nx * cosY + z1 * sinY;
  const z0 = -nx * sinY + z1 * cosY;
  const lon = Math.atan2(x0, z0);
  const lat = Math.asin(Math.max(-1, Math.min(1, y1)));
  const x = Math.floor(((lon + Math.PI) / (Math.PI * 2)) * snapshot.width);
  const y = Math.floor(((Math.PI / 2 - lat) / Math.PI) * snapshot.height);
  return {
    x: Math.max(0, Math.min(snapshot.width - 1, x)),
    y: Math.max(0, Math.min(snapshot.height - 1, y)),
  };
}

function drawProjectedPath(ctx, points, snapshot, layout, strokeStyle, lineWidth) {
  const projected = points
    .map(([x, y]) => projectCell(x, y, snapshot, layout))
    .filter((point) => point && point.z > 0.02);
  if (projected.length < 2) return;
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  projected.forEach((point, index) => {
    if (index === 0) ctx.moveTo(point.x, point.y);
    else ctx.lineTo(point.x, point.y);
  });
  ctx.stroke();
  ctx.restore();
}

function drawGlobeGrid(ctx, layout) {
  ctx.save();
  ctx.strokeStyle = "rgba(255, 255, 255, 0.09)";
  ctx.lineWidth = Math.max(1, layout.radius * 0.004);
  for (let i = -3; i <= 3; i += 1) {
    const y = layout.cy + (i / 4) * layout.radius;
    const rx = layout.radius * Math.sqrt(Math.max(0, 1 - (i / 4) ** 2));
    ctx.beginPath();
    ctx.ellipse(layout.cx, y, rx, layout.radius * 0.08, 0, 0, Math.PI * 2);
    ctx.stroke();
  }
  for (let i = 0; i < 8; i += 1) {
    ctx.save();
    ctx.translate(layout.cx, layout.cy);
    ctx.rotate((i / 8) * Math.PI);
    ctx.beginPath();
    ctx.ellipse(0, 0, layout.radius * 0.18, layout.radius, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }
  ctx.restore();
}

function renderCanvas(snapshot) {
  const canvas = state.canvas;
  const ctx = state.ctx;
  if (!canvas || !ctx) return;
  state.snapshot = snapshot;
  ensureCanvasSize();

  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);

  const bg = ctx.createLinearGradient(0, 0, 0, height);
  bg.addColorStop(0, "#92d7ff");
  bg.addColorStop(0.42, "#d9f2ff");
  bg.addColorStop(1, "#0d2d52");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = "rgba(255, 255, 255, 0.32)";
  for (let i = 0; i < 7; i += 1) {
    const x = ((i * 211 + snapshot.step_count * 0.3) % width);
    const y = height * (0.08 + (i % 4) * 0.11);
    ctx.beginPath();
    ctx.ellipse(x, y, 70 + i * 11, 16 + (i % 3) * 5, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  const radius = Math.min(width, height) * 0.405 * state.globe.zoom;
  const layout = {
    cx: width * 0.5,
    cy: height * 0.52,
    radius,
  };
  state.globe.lastRender = layout;

  ctx.save();
  ctx.shadowColor = "rgba(4, 25, 60, 0.35)";
  ctx.shadowBlur = radius * 0.18;
  ctx.shadowOffsetY = radius * 0.08;
  const ocean = ctx.createRadialGradient(
    layout.cx - radius * 0.34,
    layout.cy - radius * 0.42,
    radius * 0.12,
    layout.cx,
    layout.cy,
    radius
  );
  ocean.addColorStop(0, "#87e7ff");
  ocean.addColorStop(0.48, "#22a8e8");
  ocean.addColorStop(1, "#0865bd");
  ctx.fillStyle = ocean;
  ctx.beginPath();
  ctx.arc(layout.cx, layout.cy, radius, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.arc(layout.cx, layout.cy, radius, 0, Math.PI * 2);
  ctx.clip();

  for (let y = 0; y < snapshot.height; y += 1) {
    for (let x = 0; x < snapshot.width; x += 1) {
      const score = terrainScore(x, y, snapshot.width, snapshot.height);
      if (score < 0.18) continue;
      const point = projectCell(x, y, snapshot, layout);
      if (!point || point.z <= 0.03) continue;
      const lush = Math.max(0, Math.min(1, (score - 0.18) / 1.7));
      const size = Math.max(4, radius / Math.max(snapshot.width, snapshot.height) * 1.35 * point.scale);
      ctx.fillStyle = lush > 0.65 ? "#78d65f" : lush > 0.28 ? "#5ac56a" : "#e5d686";
      ctx.globalAlpha = 0.82 + point.z * 0.14;
      ctx.beginPath();
      ctx.ellipse(point.x, point.y, size * 1.25, size * 0.95, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1;

  drawGlobeGrid(ctx, layout);

  for (const agent of snapshot.agents) {
    if (!agent.trail || agent.trail.length < 2) continue;
    const rgb = hslToRgb(colorForRoot(agent.root_id));
    drawProjectedPath(
      ctx,
      agent.trail,
      snapshot,
      layout,
      `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, 0.34)`,
      Math.max(1.2, radius * 0.006)
    );
  }

  for (const link of snapshot.interaction_links || []) {
    const a = projectCell(link.x1, link.y1, snapshot, layout);
    const b = projectCell(link.x2, link.y2, snapshot, layout);
    if (!a || !b || a.z <= 0.02 || b.z <= 0.02) continue;
    const alpha = Math.min(0.82, 0.22 + link.affinity * 0.55);
    ctx.strokeStyle = link.same_lineage ? `rgba(255, 211, 102, ${alpha})` : `rgba(255, 255, 255, ${alpha})`;
    ctx.lineWidth = link.same_lineage ? Math.max(2, radius * 0.009) : Math.max(1.3, radius * 0.006);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.quadraticCurveTo((a.x + b.x) / 2, (a.y + b.y) / 2 - radius * 0.035, b.x, b.y);
    ctx.stroke();
  }

  for (const food of snapshot.food_cells) {
    const point = projectCell(food.x, food.y, snapshot, layout);
    if (!point || point.z <= 0.01) continue;
    const foodRadius = Math.max(2.6, radius * 0.014 * point.scale);
    ctx.save();
    ctx.shadowColor = "rgba(93, 245, 140, 0.72)";
    ctx.shadowBlur = foodRadius * 2.2;
    ctx.fillStyle = "#8dff8f";
    ctx.beginPath();
    ctx.arc(point.x, point.y, foodRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  const visibleAgents = snapshot.agents
    .map((agent) => ({ agent, point: projectCell(agent.x, agent.y, snapshot, layout) }))
    .filter((item) => item.point && item.point.z > 0.01)
    .sort((a, b) => a.point.z - b.point.z);

  for (const { agent, point } of visibleAgents) {
    const energyNorm = Math.max(0.15, Math.min(1.35, agent.energy / 100));
    const radiusAgent = Math.max(5, layout.radius * (0.026 + energyNorm * 0.004) * point.scale);
    const rootColor = colorForRoot(agent.root_id);
    const rgb = hslToRgb(rootColor);
    const agePulse = Math.max(0, 1 - (snapshot.step_count - (agent.birth_step ?? snapshot.step_count)) / 12);
    const deathFade = agent.alive ? 0 : Math.max(0, 1 - (snapshot.step_count - (agent.death_step ?? snapshot.step_count)) / 16);
    const alpha = agent.alive ? 1 : deathFade;

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(point.x, point.y);
    ctx.fillStyle = `rgba(0, 25, 40, ${0.18 + point.z * 0.16})`;
    ctx.beginPath();
    ctx.ellipse(radiusAgent * 0.28, radiusAgent * 0.76, radiusAgent * 1.1, radiusAgent * 0.42, 0, 0, Math.PI * 2);
    ctx.fill();

    const body = ctx.createRadialGradient(-radiusAgent * 0.32, -radiusAgent * 0.42, radiusAgent * 0.12, 0, 0, radiusAgent * 1.15);
    body.addColorStop(0, `rgba(${Math.min(255, rgb.r + 92)}, ${Math.min(255, rgb.g + 92)}, ${Math.min(255, rgb.b + 92)}, 1)`);
    body.addColorStop(0.52, `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, 1)`);
    body.addColorStop(1, `rgba(${Math.max(0, rgb.r - 62)}, ${Math.max(0, rgb.g - 62)}, ${Math.max(0, rgb.b - 62)}, 1)`);
    ctx.shadowColor = rootColor;
    ctx.shadowBlur = Math.max(6, radiusAgent * 0.9);
    ctx.fillStyle = body;
    ctx.beginPath();
    ctx.arc(0, -radiusAgent * 0.12, radiusAgent * (1 + agePulse * 0.25), 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;

    ctx.fillStyle = "rgba(255, 255, 255, 0.46)";
    ctx.beginPath();
    ctx.arc(-radiusAgent * 0.28, -radiusAgent * 0.42, radiusAgent * 0.25, 0, Math.PI * 2);
    ctx.fill();

    if (agent.agent_id === snapshot.selected_agent_id) {
      ctx.strokeStyle = "rgba(255, 209, 102, 0.95)";
      ctx.lineWidth = Math.max(2, radiusAgent * 0.18);
      ctx.beginPath();
      ctx.arc(0, -radiusAgent * 0.12, radiusAgent * 1.55, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (snapshot.human_control_enabled && agent.agent_id === snapshot.selected_agent_id) {
      ctx.strokeStyle = "rgba(255, 159, 67, 0.95)";
      ctx.lineWidth = Math.max(2, radiusAgent * 0.14);
      ctx.beginPath();
      ctx.arc(0, -radiusAgent * 0.12, radiusAgent * 1.9, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (agent.alive && agePulse > 0) {
      ctx.strokeStyle = `rgba(93, 245, 140, ${agePulse * 0.9})`;
      ctx.lineWidth = Math.max(1.5, radiusAgent * 0.13);
      ctx.beginPath();
      ctx.arc(0, -radiusAgent * 0.12, radiusAgent * (1.8 + agePulse * 0.35), 0, Math.PI * 2);
      ctx.stroke();
    }
    if (!agent.alive && deathFade > 0) {
      ctx.strokeStyle = `rgba(255, 100, 100, ${deathFade * 0.8})`;
      ctx.lineWidth = Math.max(1.5, radiusAgent * 0.13);
      ctx.beginPath();
      ctx.arc(0, -radiusAgent * 0.12, radiusAgent * (1.6 + deathFade * 0.45), 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.fillStyle = "rgba(6, 13, 21, 0.86)";
    ctx.font = `700 ${Math.max(9, Math.round(radiusAgent * 0.75))}px ui-sans-serif, system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(agent.agent_id), 0, -radiusAgent * 0.12);
    ctx.restore();
  }

  const shine = ctx.createRadialGradient(
    layout.cx - radius * 0.34,
    layout.cy - radius * 0.45,
    radius * 0.05,
    layout.cx - radius * 0.22,
    layout.cy - radius * 0.28,
    radius * 0.64
  );
  shine.addColorStop(0, "rgba(255, 255, 255, 0.36)");
  shine.addColorStop(0.38, "rgba(255, 255, 255, 0.1)");
  shine.addColorStop(1, "rgba(255, 255, 255, 0)");
  ctx.fillStyle = shine;
  ctx.beginPath();
  ctx.arc(layout.cx, layout.cy, radius, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();

  ctx.strokeStyle = "rgba(255,255,255,0.65)";
  ctx.lineWidth = Math.max(2, radius * 0.01);
  ctx.beginPath();
  ctx.arc(layout.cx, layout.cy, radius, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = "rgba(8, 20, 35, 0.22)";
  ctx.beginPath();
  ctx.ellipse(layout.cx, layout.cy + radius * 1.05, radius * 0.78, radius * 0.12, 0, 0, Math.PI * 2);
  ctx.fill();
}

function renderStatus(snapshot) {
  const pill = document.getElementById("statusPill");
  const mode = snapshot.ai_mode === "transformer" ? "Transformer AI" : "Baseline AI";
  const human = snapshot.human_control_enabled ? "Human control on" : "Human control off";
  const run = snapshot.paused ? "paused" : (snapshot.autoplay ? "autoplay" : "manual");
  pill.textContent = `${mode} - ${human} - ${run}`;

  document.getElementById("pauseBtn").textContent = snapshot.paused ? "Resume" : "Pause";
  document.getElementById("autoplayBtn").textContent = snapshot.autoplay ? "Autoplay on" : "Autoplay off";
  document.getElementById("humanToggle").checked = snapshot.human_control_enabled;
}

function renderTraining(training) {
  const status = document.getElementById("trainingStatus");
  const startBtn = document.getElementById("trainStartBtn");
  const stopBtn = document.getElementById("trainStopBtn");
  if (!training) {
    status.textContent = "Training unavailable.";
    startBtn.disabled = true;
    stopBtn.disabled = true;
    return;
  }
  const parts = [
    training.message || "idle",
    training.available === false ? "torch unavailable in this server environment" : null,
    training.phase ? `phase: ${training.phase}` : null,
    training.active ? `epoch ${training.epoch}/${training.epochs}` : null,
    training.active && training.batches ? `batch ${training.batch}/${training.batches}` : null,
    training.loss !== null && training.loss !== undefined ? `loss ${fmt(training.loss, 4)}` : null,
    training.error ? `error: ${training.error}` : null,
  ].filter(Boolean);
  status.textContent = parts.join(" - ");
  startBtn.disabled = !!training.active;
  startBtn.textContent = training.available === false ? "Training unavailable" : training.active ? "Training running" : "Start training";
  stopBtn.disabled = !training.active;
}

async function refresh() {
  const snapshot = await api("/api/state");
  state.snapshot = snapshot;
  renderStatus(snapshot);
  renderCanvas(snapshot);
  renderMetrics(snapshot.metrics);
  renderAgentCard(snapshot.selected_agent);
  renderLineages(snapshot.metrics.lineages || []);
  renderRelationships(snapshot.relationship_links || [], snapshot);
  renderTraining(snapshot.training);
}

function bindControls() {
  document.getElementById("pauseBtn").addEventListener("click", async () => {
    await api("/api/toggle_pause", "POST", {});
    await refresh();
  });
  document.getElementById("autoplayBtn").addEventListener("click", async () => {
    await api("/api/toggle_autoplay", "POST", {});
    await refresh();
  });
  document.getElementById("stepBtn").addEventListener("click", async () => {
    await api("/api/step", "POST", {});
    await refresh();
  });
  document.getElementById("resetBtn").addEventListener("click", async () => {
    await api("/api/reset", "POST", {});
    await refresh();
  });
  document.getElementById("humanToggle").addEventListener("change", async (event) => {
    await api("/api/human_control", "POST", { enabled: event.target.checked });
    await refresh();
  });
  document.getElementById("baselineBtn").addEventListener("click", async () => {
    await api("/api/ai_mode", "POST", { mode: "baseline" });
    await refresh();
  });
  document.getElementById("transformerBtn").addEventListener("click", async () => {
    await api("/api/ai_mode", "POST", { mode: "transformer" });
    await refresh();
  });
  document.getElementById("trainStartBtn").addEventListener("click", async () => {
    const episodes = Number(document.getElementById("trainEpisodes").value || 16);
    const epochs = Number(document.getElementById("trainEpochs").value || 1);
    const seed = Number(document.getElementById("trainSeed").value || 7);
    const status = document.getElementById("trainingStatus");
    status.textContent = "starting training...";
    try {
      const result = await api("/api/training/start", "POST", { episodes, epochs, seed });
      renderTraining(result.training);
    } catch (error) {
      status.textContent = `training did not start: ${error.message}`;
    } finally {
      await refresh();
    }
  });
  document.getElementById("trainStopBtn").addEventListener("click", async () => {
    await api("/api/training/stop", "POST", {});
    await refresh();
  });

  document.querySelectorAll("[data-action]").forEach((button) => {
    button.addEventListener("click", async () => {
      const action = Number(button.dataset.action);
      await api("/api/human_control", "POST", { enabled: true, action });
      await refresh();
    });
  });

  window.addEventListener("keydown", async (event) => {
    const keyMap = {
      ArrowUp: 1,
      ArrowRight: 2,
      ArrowDown: 3,
      ArrowLeft: 4,
      " ": 0,
    };
    if (!["h", "H", "p", "P", "a", "A", "r", "R", "s", "S", ...Object.keys(keyMap)].includes(event.key)) return;
    event.preventDefault();
    if (event.key === "h" || event.key === "H") {
      const checked = !document.getElementById("humanToggle").checked;
      await api("/api/human_control", "POST", { enabled: checked });
      await refresh();
      return;
    }
    if (event.key === "p" || event.key === "P") {
      await api("/api/toggle_pause", "POST", {});
      await refresh();
      return;
    }
    if (event.key === "a" || event.key === "A") {
      await api("/api/toggle_autoplay", "POST", {});
      await refresh();
      return;
    }
    if (event.key === "r" || event.key === "R") {
      await api("/api/reset", "POST", {});
      await refresh();
      return;
    }
    if (event.key === "s" || event.key === "S") {
      await api("/api/step", "POST", {});
      await refresh();
      return;
    }
    if (keyMap[event.key] !== undefined) {
      await api("/api/human_control", "POST", { enabled: true, action: keyMap[event.key] });
      await refresh();
    }
  });

  state.canvas = document.getElementById("worldCanvas");
  state.ctx = state.canvas.getContext("2d");
  state.canvas.addEventListener("pointerdown", (event) => {
    state.globe.dragging = true;
    state.globe.dragMoved = false;
    state.globe.lastX = event.clientX;
    state.globe.lastY = event.clientY;
    state.canvas.setPointerCapture(event.pointerId);
  });
  state.canvas.addEventListener("pointermove", (event) => {
    if (!state.globe.dragging) return;
    const dx = event.clientX - state.globe.lastX;
    const dy = event.clientY - state.globe.lastY;
    if (Math.abs(dx) + Math.abs(dy) > 1.5) state.globe.dragMoved = true;
    state.globe.lastX = event.clientX;
    state.globe.lastY = event.clientY;
    state.globe.yaw += dx * 0.006;
    state.globe.pitch = Math.max(-1.05, Math.min(1.05, state.globe.pitch + dy * 0.004));
    if (state.snapshot) renderCanvas(state.snapshot);
  });
  state.canvas.addEventListener("pointerup", (event) => {
    state.globe.dragging = false;
    if (state.canvas.hasPointerCapture(event.pointerId)) {
      state.canvas.releasePointerCapture(event.pointerId);
    }
  });
  state.canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const delta = event.deltaY > 0 ? -0.08 : 0.08;
    state.globe.zoom = Math.max(0.72, Math.min(1.34, state.globe.zoom + delta));
    if (state.snapshot) renderCanvas(state.snapshot);
  }, { passive: false });
  state.canvas.addEventListener("click", async (event) => {
    if (!state.snapshot) return;
    if (state.globe.dragMoved) {
      state.globe.dragMoved = false;
      return;
    }
    const rect = state.canvas.getBoundingClientRect();
    const layout = state.globe.lastRender;
    if (!layout) return;
    const cssLayout = {
      cx: layout.cx / state.dpr,
      cy: layout.cy / state.dpr,
      radius: layout.radius / state.dpr,
    };
    const cell = inverseProject(event.clientX, event.clientY, rect, state.snapshot, cssLayout);
    if (!cell) return;
    const agent = state.snapshot.agents.find((item) => Math.abs(item.x - cell.x) <= 1 && Math.abs(item.y - cell.y) <= 1 && item.alive);
    if (agent) {
      await api("/api/select_agent", "POST", { agent_id: agent.agent_id });
      await refresh();
    }
  });

  window.addEventListener("resize", () => {
    if (state.resizePending) return;
    state.resizePending = true;
    requestAnimationFrame(() => {
      state.resizePending = false;
      if (state.snapshot) {
        renderCanvas(state.snapshot);
      }
    });
  });
}

async function main() {
  bindControls();
  await refresh();
  setInterval(refresh, 300);
}

window.render_game_to_text = () => {
  const snapshot = state.snapshot;
  if (!snapshot) return JSON.stringify({ status: "loading" });
  return JSON.stringify({
    view: "cartoon_globe",
    controls: "drag rotates, wheel zooms, click visible agent selects",
    globe: {
      yaw: Number(state.globe.yaw.toFixed(3)),
      pitch: Number(state.globe.pitch.toFixed(3)),
      zoom: Number(state.globe.zoom.toFixed(2)),
    },
    step_count: snapshot.step_count,
    selected_agent_id: snapshot.selected_agent_id,
    population: snapshot.metrics?.population,
    food: snapshot.metrics?.food,
    visible_agents: snapshot.agents
      .map((agent) => ({ agent, point: state.globe.lastRender ? projectCell(agent.x, agent.y, snapshot, state.globe.lastRender) : null }))
      .filter((item) => item.point && item.point.z > 0)
      .slice(0, 12)
      .map((item) => ({
        id: item.agent.agent_id,
        x: item.agent.x,
        y: item.agent.y,
        energy: Math.round(item.agent.energy),
        selected: item.agent.agent_id === snapshot.selected_agent_id,
      })),
  });
};

window.advanceTime = (ms = 300) => {
  if (state.snapshot) {
    state.globe.yaw += Math.max(0.002, Math.min(0.02, ms / 60000));
    renderCanvas(state.snapshot);
  }
};

main().catch((err) => {
  console.error(err);
  document.getElementById("statusPill").textContent = "Failed to load EvoWorld";
});
