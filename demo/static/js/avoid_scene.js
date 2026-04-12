/**
 * Obstacle Avoidance Demo – Static Scenario
 *
 * A wide channel with our vessel at the bottom, two stationary obstacle
 * ships and one reef placed ahead. Each obstacle has a visible minimum
 * safety zone. The vessel stays put until the user issues an "avoid"
 * command, then it navigates a pre-computed path through the hazards
 * to the far end of the channel.
 */
const AvoidScene = (() => {

  let canvas, ctx, W, H, dpr = 1;

  // ---- Dimensions ----
  const BOAT_LEN = 28, BOAT_W = 13;
  const OBS_LEN  = 32, OBS_W  = 14;
  const REEF_R   = 18;
  const SAFE_R   = 50;
  const NAV_SPEED = 0.75;

  // ---- Waves ----
  const waves = [];
  function initWaves() {
    waves.length = 0;
    for (let i = 0; i < 60; i++)
      waves.push({ x: Math.random() * W, y: Math.random() * H,
        r: 1 + Math.random() * 2, spd: 0.1 + Math.random() * 0.2,
        ph: Math.random() * Math.PI * 2 });
  }

  // ---- Static obstacles (positioned relative to W,H on reset) ----
  const hazards = [
    { type: 'ship', x: 0, y: 0, angle: Math.PI * 0.15,
      color: '#ff6b81', label: 'VESSEL-A' },
    { type: 'ship', x: 0, y: 0, angle: Math.PI * 0.85,
      color: '#ffa502', label: 'VESSEL-B' },
    { type: 'reef',  x: 0, y: 0, angle: 0,
      color: '#a0522d', label: 'REEF' },
  ];

  function placeHazards() {
    hazards[0].x = W * 0.32; hazards[0].y = H * 0.48;
    hazards[1].x = W * 0.62; hazards[1].y = H * 0.62;
    hazards[2].x = W * 0.50; hazards[2].y = H * 0.28;
  }

  // ---- Our vessel ----
  const boat = {
    x: 0, y: 0, angle: -Math.PI / 2,
    speed: 0, state: 'idle',
    wake: [], waypoints: [], wpIdx: 0,
  };

  let plannedPath = [];
  let pathAlpha = 1;

  function resetBoat() {
    boat.x = W * 0.48; boat.y = H * 0.88;
    boat.angle = -Math.PI / 2; boat.speed = 0;
    boat.state = 'idle';
    boat.wake = []; boat.waypoints = []; boat.wpIdx = 0;
    plannedPath = []; pathAlpha = 1;
  }

  // ---- Notification ----
  let notifText = '', notifAlpha = 0;
  function showNotification(t) { notifText = t; notifAlpha = 1; }

  // ---- Init / resize ----
  function init(el) {
    canvas = el; ctx = canvas.getContext('2d');
    resize();
    window.addEventListener('resize', resize);
    initWaves(); placeHazards(); resetBoat();
    showNotification('Awaiting avoid command');
    requestAnimationFrame(loop);
  }

  function resize() {
    dpr = window.devicePixelRatio || 1;
    const r = canvas.parentElement.getBoundingClientRect();
    W = r.width; H = r.height;
    canvas.width = W * dpr; canvas.height = H * dpr;
    canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    initWaves(); placeHazards();
  }

  // ========== Drawing ==========

  function drawSea(t) {
    const g = ctx.createLinearGradient(0, 0, 0, H);
    g.addColorStop(0, '#061729'); g.addColorStop(1, '#0a2944');
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = 'rgba(0,188,212,0.03)'; ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 50) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 0; y < H; y += 50) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

    ctx.fillStyle = 'rgba(100,210,230,0.10)';
    for (const w of waves) {
      w.x += w.spd; if (w.x > W + 5) w.x = -5;
      ctx.beginPath();
      ctx.arc(w.x, w.y + Math.sin(t * 0.001 + w.ph) * 2, w.r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawChannel() {
    const cx = W * 0.48, hw = W * 0.38;
    ctx.fillStyle = 'rgba(0,188,212,0.03)';
    ctx.fillRect(cx - hw, 0, hw * 2, H);
    ctx.setLineDash([10, 8]); ctx.strokeStyle = 'rgba(0,188,212,0.15)'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(cx - hw, 0); ctx.lineTo(cx - hw, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx + hw, 0); ctx.lineTo(cx + hw, H); ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawShip(x, y, angle, len, hw, body, bridge, stroke) {
    ctx.save(); ctx.translate(x, y); ctx.rotate(angle);
    const hl = hw / 2;
    ctx.fillStyle = body; ctx.strokeStyle = stroke; ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(len * 0.6, 0);
    ctx.lineTo(len * 0.1, -hl);
    ctx.lineTo(-len * 0.4, -hl * 0.85);
    ctx.lineTo(-len * 0.4,  hl * 0.85);
    ctx.lineTo(len * 0.1,  hl);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle = bridge;
    ctx.fillRect(-len * 0.12, -hl * 0.4, len * 0.22, hl * 0.8);
    ctx.restore();
  }

  function drawReef(x, y, t) {
    const pulse = 0.5 + Math.sin(t * 0.003) * 0.15;
    ctx.fillStyle = `rgba(139,90,43,${pulse})`;
    ctx.beginPath();
    ctx.moveTo(x, y - REEF_R);
    ctx.lineTo(x + REEF_R * 0.8, y + REEF_R * 0.5);
    ctx.lineTo(x - REEF_R * 0.8, y + REEF_R * 0.5);
    ctx.closePath(); ctx.fill();
    ctx.strokeStyle = `rgba(180,120,60,${pulse})`; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.fillStyle = `rgba(210,150,80,${pulse * 0.8})`;
    ctx.beginPath();
    ctx.moveTo(x - 4, y - REEF_R * 0.3);
    ctx.lineTo(x + REEF_R * 0.4, y + REEF_R * 0.3);
    ctx.lineTo(x - REEF_R * 0.4, y + REEF_R * 0.3);
    ctx.closePath(); ctx.fill();
  }

  function drawHazard(h, t) {
    const pulse = 0.4 + Math.sin(t * 0.004 + h.y) * 0.15;

    // Safety zone
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = `rgba(255,71,87,${pulse * 0.45})`;
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(h.x, h.y, SAFE_R, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);

    const gr = ctx.createRadialGradient(h.x, h.y, 0, h.x, h.y, SAFE_R);
    gr.addColorStop(0, `rgba(255,71,87,${pulse * 0.08})`);
    gr.addColorStop(1, 'rgba(255,71,87,0)');
    ctx.fillStyle = gr;
    ctx.beginPath(); ctx.arc(h.x, h.y, SAFE_R, 0, Math.PI * 2); ctx.fill();

    if (h.type === 'ship')
      drawShip(h.x, h.y, h.angle, OBS_LEN, OBS_W, h.color, '#c0392b', '#c0392b');
    else
      drawReef(h.x, h.y, t);

    ctx.fillStyle = `rgba(255,255,255,${Math.min(pulse + 0.4, 0.9)})`;
    ctx.font = 'bold 10px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(h.label, h.x, h.y - (h.type === 'ship' ? OBS_W * 0.5 + 10 : REEF_R + 10));
  }

  function drawSafetyLabel() {
    ctx.font = '10px monospace'; ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(255,71,87,0.5)';
    ctx.fillText(`Safety zone: ${SAFE_R}m`, 16, 20);
  }

  function drawOurBoat() {
    for (let i = 0; i < boat.wake.length; i++) {
      const w = boat.wake[i];
      ctx.fillStyle = `rgba(160,220,255,${(1 - i / boat.wake.length) * 0.15})`;
      ctx.beginPath(); ctx.arc(w.x, w.y, 2 + i * 0.35, 0, Math.PI * 2); ctx.fill();
    }
    drawShip(boat.x, boat.y, boat.angle, BOAT_LEN, BOAT_W,
             '#e0e8f0', '#00bcd4', '#90a4ae');
    ctx.fillStyle = 'rgba(0,210,255,0.6)';
    ctx.font = 'bold 11px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('OWN VESSEL', boat.x, boat.y + BOAT_W + 14);
  }

  function drawPlannedPath() {
    if (plannedPath.length < 2 || pathAlpha <= 0) return;
    ctx.globalAlpha = pathAlpha;

    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = 'rgba(46,213,115,0.55)'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(plannedPath[0].x, plannedPath[0].y);
    for (let i = 1; i < plannedPath.length; i++)
      ctx.lineTo(plannedPath[i].x, plannedPath[i].y);
    ctx.stroke(); ctx.setLineDash([]);

    for (let i = 0; i < plannedPath.length; i++) {
      const p = plannedPath[i];
      ctx.fillStyle = i <= boat.wpIdx
        ? 'rgba(46,213,115,0.2)' : 'rgba(46,213,115,0.8)';
      ctx.beginPath(); ctx.arc(p.x, p.y, 4, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  function drawHUD() {
    const heading = (((-boat.angle * 180 / Math.PI) + 90 + 360) % 360).toFixed(0);
    let minDist = Infinity;
    for (const h of hazards) {
      const d = Math.hypot(h.x - boat.x, h.y - boat.y);
      if (d < minDist) minDist = d;
    }

    let statusText, statusColor;
    switch (boat.state) {
      case 'idle':     statusText = 'STANDBY';  statusColor = '#ffa502'; break;
      case 'avoiding': statusText = 'AVOIDING'; statusColor = '#ff4757'; break;
      case 'done':     statusText = 'CLEAR';    statusColor = '#2ed573'; break;
      default:         statusText = 'STANDBY';  statusColor = '#ffa502';
    }

    const route = chosenRouteName ? `  [${chosenRouteName}]` : '';
    const info = `HDG ${heading}\u00B0  |  SPD ${boat.speed.toFixed(1)} kn  |  MIN DIST ${Math.round(minDist)}m  |`;
    ctx.font = '11px monospace'; ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(255,255,255,0.4)';
    ctx.fillText(info, 16, H - 14);
    ctx.fillStyle = statusColor;
    const statusStr = `  ${statusText}`;
    ctx.fillText(statusStr, 16 + ctx.measureText(info).width, H - 14);
    if (route) {
      ctx.fillStyle = 'rgba(46,213,115,0.5)';
      ctx.fillText(route, 16 + ctx.measureText(info + statusStr).width, H - 14);
    }
  }

  function drawNotification(t) {
    if (notifAlpha <= 0) return;
    notifAlpha -= 0.003;
    ctx.globalAlpha = Math.min(notifAlpha, 1);
    ctx.font = '600 13px sans-serif';
    const tw = ctx.measureText(notifText).width;
    const nx = W / 2, ny = 36;
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.beginPath(); ctx.roundRect(nx - tw / 2 - 16, ny - 14, tw + 32, 28, 14); ctx.fill();
    ctx.fillStyle = '#fff'; ctx.textAlign = 'center';
    ctx.fillText(notifText, nx, ny + 4);
    ctx.globalAlpha = 1;
  }

  // ========== Update ==========

  function angleLerp(a, b, f) {
    let d = b - a;
    while (d >  Math.PI) d -= Math.PI * 2;
    while (d < -Math.PI) d += Math.PI * 2;
    return a + d * f;
  }

  function updateBoat() {
    // Wake trail
    if (boat.speed > 0.1) {
      const bx = boat.x - Math.cos(boat.angle) * BOAT_LEN * 0.45;
      const by = boat.y - Math.sin(boat.angle) * BOAT_LEN * 0.45;
      boat.wake.unshift({ x: bx + (Math.random() - 0.5) * 3,
                           y: by + (Math.random() - 0.5) * 3 });
      if (boat.wake.length > 35) boat.wake.pop();
    } else if (boat.wake.length) boat.wake.pop();

    if (boat.state === 'idle') {
      boat.speed = 0;

    } else if (boat.state === 'avoiding') {
      if (boat.wpIdx < boat.waypoints.length) {
        const wp = boat.waypoints[boat.wpIdx];
        const dx = wp.x - boat.x, dy = wp.y - boat.y;
        const dist = Math.hypot(dx, dy);
        boat.angle = angleLerp(boat.angle, Math.atan2(dy, dx), 0.045);
        boat.speed = NAV_SPEED;
        boat.x += Math.cos(boat.angle) * boat.speed;
        boat.y += Math.sin(boat.angle) * boat.speed;
        if (dist < 10) boat.wpIdx++;
      } else {
        boat.state = 'done';
        boat.speed = 0;
        showNotification('Avoidance complete – safe passage');
      }

      if (pathAlpha > 0 && boat.wpIdx > 0)
        pathAlpha = Math.max(1 - boat.wpIdx / boat.waypoints.length * 0.3, 0.4);
    } else if (boat.state === 'done') {
      boat.speed = 0;
      if (pathAlpha > 0) pathAlpha = Math.max(pathAlpha - 0.005, 0);
    }
  }

  // ========== Path planning ==========

  function pushOutside(px, py) {
    const clearance = SAFE_R + 18;
    let x = px, y = py;
    for (let iter = 0; iter < 4; iter++) {
      for (const h of hazards) {
        const dx = x - h.x, dy = y - h.y;
        const d = Math.hypot(dx, dy);
        if (d < clearance && d > 0.1) {
          x = h.x + (dx / d) * clearance;
          y = h.y + (dy / d) * clearance;
        }
      }
    }
    return { x, y };
  }

  function subdivideAndPush(points) {
    const clearance = SAFE_R + 18;
    let result = [points[0]];
    for (let i = 1; i < points.length; i++) {
      const a = result[result.length - 1], b = points[i];
      const segLen = Math.hypot(b.x - a.x, b.y - a.y);
      const steps = Math.max(Math.ceil(segLen / 15), 1);
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        const mx = a.x + (b.x - a.x) * t;
        const my = a.y + (b.y - a.y) * t;
        result.push(pushOutside(mx, my));
      }
    }
    return result;
  }

  function buildRouteA() {
    const gap = SAFE_R + 22;
    const h0 = hazards[0], h2 = hazards[2];

    const coarse = [
      { x: h0.x - gap,       y: (boat.y + h0.y) * 0.5 },
      { x: h0.x - gap,       y: h0.y },
      { x: h0.x - gap * 0.5, y: h0.y - gap },
      { x: h2.x + gap,       y: h2.y + gap * 0.2 },
      { x: h2.x + gap,       y: h2.y - gap * 0.6 },
      { x: W * 0.48,         y: 50 },
    ].map(p => pushOutside(p.x, p.y));

    return subdivideAndPush(coarse);
  }

  function buildRouteB() {
    const gap = SAFE_R + 22;
    const h1 = hazards[1], h2 = hazards[2];

    const coarse = [
      { x: h1.x + gap,       y: (boat.y + h1.y) * 0.5 },
      { x: h1.x + gap,       y: h1.y },
      { x: h1.x + gap * 0.5, y: h1.y - gap },
      { x: h2.x + gap,       y: h2.y + gap * 0.3 },
      { x: h2.x + gap,       y: h2.y - gap * 0.5 },
      { x: W * 0.48,         y: 50 },
    ].map(p => pushOutside(p.x, p.y));

    return subdivideAndPush(coarse);
  }

  let chosenRouteName = '';

  function buildAvoidancePath() {
    if (Math.random() < 0.5) {
      chosenRouteName = 'Route A (port side)';
      return buildRouteA();
    } else {
      chosenRouteName = 'Route B (starboard side)';
      return buildRouteB();
    }
  }

  // ========== Public API ==========

  function executeAction(action) {
    if (!action) return;

    if (action.action === 'avoid') {
      if (boat.state !== 'idle') return;

      const wp = buildAvoidancePath();
      boat.waypoints = wp;
      boat.wpIdx = 0;
      boat.state = 'avoiding';
      pathAlpha = 1;
      plannedPath = [{ x: boat.x, y: boat.y }, ...wp];
      showNotification('Executing ' + chosenRouteName);

    } else if (action.action === 'stop') {
      boat.speed = 0;
      boat.state = 'idle';
      plannedPath = [];
      showNotification('All stop');
    }
  }

  // ========== Render loop ==========

  function loop(t) {
    ctx.clearRect(0, 0, W, H);
    drawSea(t);
    drawChannel();
    drawPlannedPath();
    for (const h of hazards) drawHazard(h, t);
    updateBoat();
    drawOurBoat();
    drawSafetyLabel();
    drawHUD();
    drawNotification(t);
    requestAnimationFrame(loop);
  }

  return { init, executeAction, showNotification };
})();
