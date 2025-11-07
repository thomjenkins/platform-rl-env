const canvas = document.getElementById('gameCanvas');
const ctx = canvas.getContext('2d');
const feedbackEl = document.getElementById('feedback');
const statHealth = document.getElementById('statHealth');
const statHunger = document.getElementById('statHunger');
const statRisk = document.getElementById('statRisk');
const statReward = document.getElementById('statReward');

const designerState = {
  platforms: [],
  food_items: [],
  enemies: [],
  safe_zones: [],
};

let currentState = null;
let lastReward = 0;
let hydrated = false;

function setFeedback(message, accent = true) {
  if (!feedbackEl) return;
  feedbackEl.textContent = message;
  feedbackEl.style.color = accent ? 'var(--accent-secondary)' : 'var(--muted)';
}

function toNumber(value) {
  const parsed = parseFloat(value);
  return Number.isFinite(parsed) ? parsed : undefined;
}

function updateStats() {
  if (!currentState) return;
  const { player } = currentState;
  statHealth.textContent = player ? player.health.toFixed(1) : '0';
  statHunger.textContent = player ? player.hunger.toFixed(1) : '0';
  statRisk.textContent = player ? player.risk.toFixed(1) : '0';
  statReward.textContent = lastReward.toFixed(2);
}

function drawActorCircle(x, y, radius, color) {
  ctx.beginPath();
  ctx.fillStyle = color;
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fill();
}

function drawCanvas() {
  if (!ctx || !currentState) return;
  const { level, player } = currentState;
  const theme = level.theme || {};

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = theme.background || '#111425';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  level.safe_zones.forEach((zone) => {
    ctx.save();
    ctx.globalAlpha = 0.3;
    ctx.fillStyle = theme.safe_zone || '#48c9b0';
    ctx.fillRect(zone.x, zone.y, zone.width, zone.height);
    ctx.restore();
  });

  level.platforms.forEach((platform) => {
    ctx.fillStyle = platform.type === 'ground' ? (theme.ground || '#3d405b') : (theme.platform || '#5f6c7b');
    ctx.fillRect(platform.x, platform.y, platform.width, platform.height);
  });

  level.food_items.forEach((food) => {
    drawActorCircle(food.x, food.y, food.size || 12, theme.food || '#ffd166');
  });

  level.enemies.forEach((enemy) => {
    drawActorCircle(enemy.x, enemy.y, enemy.size || 12, theme.enemy || '#ef476f');
  });

  if (player) {
    drawActorCircle(player.position[0], player.position[1], 12, theme.player || '#06d6a0');
  }

  // Designer overlay
  if (designerState.platforms.length || designerState.food_items.length || designerState.enemies.length || designerState.safe_zones.length) {
    ctx.save();
    ctx.setLineDash([6, 6]);
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ffffff66';
    designerState.platforms.forEach((platform) => {
      ctx.strokeRect(platform.x, platform.y, platform.width, platform.height);
    });
    ctx.strokeStyle = '#ffd166aa';
    designerState.food_items.forEach((food) => {
      drawActorCircle(food.x, food.y, 8, 'rgba(255, 209, 102, 0.45)');
    });
    ctx.strokeStyle = '#ef476faa';
    designerState.enemies.forEach((enemy) => {
      drawActorCircle(enemy.x, enemy.y, 10, 'rgba(239, 71, 111, 0.45)');
    });
    ctx.strokeStyle = '#48c9b0aa';
    designerState.safe_zones.forEach((zone) => {
      ctx.strokeRect(zone.x, zone.y, zone.width, zone.height);
    });
    ctx.restore();
  }
}

function renderList(listElement, collection, formatter) {
  listElement.innerHTML = '';
  collection.forEach((item, index) => {
    const li = document.createElement('li');
    li.innerHTML = `<span>${formatter(item)}</span>`;
    const removeButton = document.createElement('button');
    removeButton.textContent = 'Remove';
    removeButton.addEventListener('click', () => {
      collection.splice(index, 1);
      renderDesignerLists();
      drawCanvas();
    });
    li.appendChild(removeButton);
    listElement.appendChild(li);
  });
}

function renderDesignerLists() {
  renderList(document.getElementById('platformList'), designerState.platforms, (p) => `(${p.x}, ${p.y}) • ${p.width}×${p.height}`);
  renderList(document.getElementById('foodList'), designerState.food_items, (f) => `(${f.x}, ${f.y}) • value ${f.value}`);
  renderList(document.getElementById('enemyList'), designerState.enemies, (e) => `(${e.x}, ${e.y}) • dmg ${e.damage}`);
  renderList(document.getElementById('safeList'), designerState.safe_zones, (s) => `(${s.x}, ${s.y}) • ${s.width}×${s.height}`);
}

function gatherRewardRules() {
  return {
    food_reward: toNumber(document.getElementById('rewardFood').value),
    hunger_bonus_scale: toNumber(document.getElementById('rewardHunger').value),
    health_bonus_scale: toNumber(document.getElementById('rewardHealth').value),
    speed_bonus_max: toNumber(document.getElementById('rewardSpeed').value),
    speed_bonus_decay: toNumber(document.getElementById('rewardSpeedDecay').value),
    boundary_touch_penalty: toNumber(document.getElementById('rewardBoundary').value),
    level_completion_reward: toNumber(document.getElementById('rewardCompletion').value),
    efficiency_bonus: toNumber(document.getElementById('rewardEfficiency').value),
  };
}

function gatherTheme() {
  return {
    background: document.getElementById('themeBackground').value,
    ground: document.getElementById('themeGround').value,
    platform: document.getElementById('themePlatform').value,
    food: document.getElementById('themeFood').value,
    enemy: document.getElementById('themeEnemy').value,
    safe_zone: document.getElementById('themeSafe').value,
    player: document.getElementById('themePlayer').value,
  };
}

function buildLevelPayload() {
  const payload = {
    platforms: designerState.platforms.map((p) => ({
      x: p.x,
      y: p.y,
      width: p.width,
      height: p.height,
      type: p.type || 'platform',
    })),
    food_items: designerState.food_items.map((f) => ({
      x: f.x,
      y: f.y,
      size: f.size || 12,
      value: f.value || 25,
    })),
    enemies: designerState.enemies.map((e) => ({
      x: e.x,
      y: e.y,
      size: e.size || 12,
      damage: e.damage || 10,
      patrol_range: e.patrol_range || 20,
      speed: e.speed || 0.3,
    })),
    safe_zones: designerState.safe_zones.map((s) => ({
      x: s.x,
      y: s.y,
      width: s.width,
      height: s.height,
      heal_rate: s.heal_rate || 0.05,
    })),
  };

  const startX = toNumber(document.getElementById('playerStartX').value);
  const startY = toNumber(document.getElementById('playerStartY').value);
  if (startX !== undefined && startY !== undefined) {
    payload.player_start = { x: startX, y: startY };
  }

  return payload;
}

async function fetchState(initial = false) {
  const res = await fetch('/api/state');
  currentState = await res.json();
  if (initial || !hydrated) {
    hydrateControlsFromState();
    hydrated = true;
  }
  drawCanvas();
  updateStats();
}

async function sendAction(action) {
  const res = await fetch('/api/step', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action }),
  });
  const result = await res.json();
  currentState = result.state;
  lastReward = result.reward;
  drawCanvas();
  updateStats();
  const { terminated, truncated } = result;
  if (terminated || truncated) {
    setFeedback('Episode finished — reset to play again.');
  } else {
    setFeedback(`Action reward: ${lastReward.toFixed(2)}`);
  }
}

async function applyDesign() {
  const payload = {
    level: buildLevelPayload(),
    reward_rules: gatherRewardRules(),
    theme: gatherTheme(),
  };

  const res = await fetch('/api/reset', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  currentState = await res.json();
  lastReward = 0;
  drawCanvas();
  updateStats();
  setFeedback('Design applied successfully!');
}

async function resetEpisode() {
  const res = await fetch('/api/reset', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({}),
  });
  currentState = await res.json();
  lastReward = 0;
  drawCanvas();
  updateStats();
  setFeedback('Episode reset.');
}

function clearDesign() {
  designerState.platforms = [];
  designerState.food_items = [];
  designerState.enemies = [];
  designerState.safe_zones = [];
  renderDesignerLists();
  drawCanvas();
  setFeedback('Design cleared.');
}

function applyCurrentLevelToDesigner() {
  if (!currentState) return;
  const { level } = currentState;
  designerState.platforms = level.platforms
    .filter((p) => p.type !== 'ground')
    .map((p) => ({ x: Math.round(p.x), y: Math.round(p.y), width: p.width, height: p.height, type: p.type }));
  designerState.food_items = level.food_items.map((f) => ({ x: Math.round(f.x), y: Math.round(f.y), value: f.value, size: f.size }));
  designerState.enemies = level.enemies.map((e) => ({ x: Math.round(e.x), y: Math.round(e.y), damage: e.damage, size: e.size, patrol_range: e.patrol_range, speed: e.speed }));
  designerState.safe_zones = level.safe_zones.map((s) => ({ x: s.x, y: s.y, width: s.width, height: s.height, heal_rate: s.heal_rate }));
  if (level.player) {
    document.getElementById('playerStartX').value = Math.round(level.player.x || 400);
    document.getElementById('playerStartY').value = Math.round(level.player.y || 480);
  }
  renderDesignerLists();
  drawCanvas();
  setFeedback('Loaded current level into the designer.');
}

function hydrateControlsFromState() {
  if (!currentState) return;
  const { level } = currentState;
  const rules = level.reward_rules || {};
  document.getElementById('rewardFood').value = rules.food_reward ?? 100;
  document.getElementById('rewardHunger').value = rules.hunger_bonus_scale ?? 50;
  document.getElementById('rewardHealth').value = rules.health_bonus_scale ?? 50;
  document.getElementById('rewardSpeed').value = rules.speed_bonus_max ?? 100;
  document.getElementById('rewardSpeedDecay').value = rules.speed_bonus_decay ?? 10;
  document.getElementById('rewardBoundary').value = rules.boundary_touch_penalty ?? 0.5;
  document.getElementById('rewardCompletion').value = rules.level_completion_reward ?? 2000;
  document.getElementById('rewardEfficiency').value = rules.efficiency_bonus ?? 1000;

  const theme = level.theme || {};
  const safeColor = typeof theme.safe_zone === 'string' && theme.safe_zone.startsWith('#') ? theme.safe_zone : '#48c9b0';
  document.getElementById('themeBackground').value = theme.background || '#1b1e34';
  document.getElementById('themeGround').value = theme.ground || '#3d405b';
  document.getElementById('themePlatform').value = theme.platform || '#5f6c7b';
  document.getElementById('themeFood').value = theme.food || '#ffd166';
  document.getElementById('themeEnemy').value = theme.enemy || '#ef476f';
  document.getElementById('themeSafe').value = safeColor;
  document.getElementById('themePlayer').value = theme.player || '#06d6a0';

  if (level.player) {
    document.getElementById('playerStartX').value = Math.round(level.player.x || 400);
    document.getElementById('playerStartY').value = Math.round(level.player.y || 480);
  }
}

function initDesignerControls() {
  document.getElementById('addPlatform').addEventListener('click', () => {
    const x = toNumber(document.getElementById('platformX').value);
    const y = toNumber(document.getElementById('platformY').value);
    const width = toNumber(document.getElementById('platformWidth').value);
    const height = toNumber(document.getElementById('platformHeight').value);
    if (x === undefined || y === undefined || width === undefined || height === undefined) return;
    designerState.platforms.push({ x, y, width, height, type: 'platform' });
    renderDesignerLists();
    drawCanvas();
  });

  document.getElementById('addFood').addEventListener('click', () => {
    const x = toNumber(document.getElementById('foodX').value);
    const y = toNumber(document.getElementById('foodY').value);
    const value = toNumber(document.getElementById('foodValue').value) ?? 25;
    if (x === undefined || y === undefined) return;
    designerState.food_items.push({ x, y, value, size: 12 });
    renderDesignerLists();
    drawCanvas();
  });

  document.getElementById('addEnemy').addEventListener('click', () => {
    const x = toNumber(document.getElementById('enemyX').value);
    const y = toNumber(document.getElementById('enemyY').value);
    const damage = toNumber(document.getElementById('enemyDamage').value) ?? 10;
    if (x === undefined || y === undefined) return;
    designerState.enemies.push({ x, y, damage, size: 12, patrol_range: 20, speed: 0.35 });
    renderDesignerLists();
    drawCanvas();
  });

  document.getElementById('addSafe').addEventListener('click', () => {
    const x = toNumber(document.getElementById('safeX').value);
    const y = toNumber(document.getElementById('safeY').value);
    const width = toNumber(document.getElementById('safeWidth').value);
    const height = toNumber(document.getElementById('safeHeight').value);
    if (x === undefined || y === undefined || width === undefined || height === undefined) return;
    designerState.safe_zones.push({ x, y, width, height, heal_rate: 0.05 });
    renderDesignerLists();
    drawCanvas();
  });

  document.getElementById('applyDesign').addEventListener('click', () => {
    applyDesign().catch((err) => setFeedback(`Failed to apply design: ${err}`, true));
  });

  document.getElementById('resetDesign').addEventListener('click', clearDesign);
  document.getElementById('loadDefault').addEventListener('click', applyCurrentLevelToDesigner);
  document.getElementById('resetEpisode').addEventListener('click', () => {
    resetEpisode().catch((err) => setFeedback(`Reset failed: ${err}`, true));
  });

  document.querySelectorAll('.action-button').forEach((button) => {
    button.addEventListener('click', () => {
      const action = Number(button.dataset.action || 0);
      sendAction(action).catch((err) => setFeedback(`Action failed: ${err}`, true));
    });
  });
}

fetchState(true).then(() => {
  renderDesignerLists();
  initDesignerControls();
  setFeedback('Ready to build your world!');
});
