/**
 * 2D top-down maritime scene rendered on HTML5 Canvas.
 * Includes: sea, harbor, anchorage zones, channel, compass, and a controllable boat.
 */
const MaritimeScene = (() => {

  let canvas, ctx;
  let W, H;
  let dpr = 1;

  // ---- Scene locations (normalised 0-1, mapped to canvas on render) ----
  const LOCATIONS = {
    anchorage_1: { nx: 0.25, ny: 0.30, label: '1号锚地', radius: 50 },
    anchorage_2: { nx: 0.60, ny: 0.20, label: '2号锚地', radius: 45 },
    anchorage_3: { nx: 0.45, ny: 0.65, label: '3号锚地', radius: 42 },
    channel:     { nx: 0.78, ny: 0.50, label: '主航道 / TSS', isChannel: true },
    harbor:      { nx: 0.12, ny: 0.78, label: '港区', radius: 55 },
    dock:        { nx: 0.08, ny: 0.90, label: '码头', isDock: true },
  };

  function loc(key) {
    const l = LOCATIONS[key];
    return { x: l.nx * W, y: l.ny * H };
  }

  // ---- Water wave particles ----
  const waves = [];
  const WAVE_COUNT = 60;

  function initWaves() {
    waves.length = 0;
    for (let i = 0; i < WAVE_COUNT; i++) {
      waves.push({
        x: Math.random() * W,
        y: Math.random() * H,
        r: 1 + Math.random() * 2,
        speed: 0.15 + Math.random() * 0.3,
        phase: Math.random() * Math.PI * 2,
      });
    }
  }

  // ---- Boat state ----
  const boat = {
    x: 0, y: 0,
    angle: -Math.PI / 2,   // pointing up
    targetX: 0, targetY: 0,
    targetAngle: -Math.PI / 2,
    speed: 0,
    state: 'idle',          // idle | moving | anchored | rotating | avoiding
    wake: [],
    anchorDrop: 0,
    notification: '',
  };

  const BOAT_LEN = 28;
  const BOAT_W = 12;

  // ---- Initialisation ----

  function init(canvasEl) {
    canvas = canvasEl;
    ctx = canvas.getContext('2d');
    resize();
    window.addEventListener('resize', resize);

    boat.x = W * 0.50;
    boat.y = H * 0.50;
    boat.targetX = boat.x;
    boat.targetY = boat.y;

    initWaves();
    requestAnimationFrame(loop);
  }

  function resize() {
    dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    W = rect.width;
    H = rect.height;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.width = W + 'px';
    canvas.style.height = H + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    initWaves();
  }

  // ---- Drawing helpers ----

  function drawSea(t) {
    const grd = ctx.createLinearGradient(0, 0, 0, H);
    grd.addColorStop(0, '#071c30');
    grd.addColorStop(1, '#0a2a4a');
    ctx.fillStyle = grd;
    ctx.fillRect(0, 0, W, H);

    // subtle grid
    ctx.strokeStyle = 'rgba(0,188,212,0.04)';
    ctx.lineWidth = 1;
    const gs = 60;
    for (let x = 0; x < W; x += gs) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    }
    for (let y = 0; y < H; y += gs) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
    }

    // wave particles
    ctx.fillStyle = 'rgba(100,200,220,0.15)';
    for (const w of waves) {
      w.x += w.speed;
      if (w.x > W + 5) w.x = -5;
      const yOff = Math.sin(t * 0.001 + w.phase) * 2;
      ctx.beginPath();
      ctx.arc(w.x, w.y + yOff, w.r, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawAnchorage(key, t) {
    const l = LOCATIONS[key];
    const cx = l.nx * W;
    const cy = l.ny * H;
    const r = l.radius * (W / 900);

    // dashed circle
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = 'rgba(255,167,38,0.35)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // fill
    ctx.fillStyle = 'rgba(255,167,38,0.05)';
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();

    // anchor icon
    ctx.fillStyle = 'rgba(255,167,38,0.3)';
    ctx.font = `${14 * (W/900)}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText('⚓', cx, cy + 4);

    // label
    ctx.fillStyle = 'rgba(255,167,38,0.6)';
    ctx.font = `600 ${11 * (W/900)}px sans-serif`;
    ctx.fillText(l.label, cx, cy + r + 14 * (W/900));
  }

  function drawChannel(t) {
    const l = LOCATIONS.channel;
    const cx = l.nx * W;
    const topY = H * 0.08;
    const botY = H * 0.92;
    const chW = 40 * (W / 900);

    // channel fill
    ctx.fillStyle = 'rgba(0,188,212,0.06)';
    ctx.fillRect(cx - chW, topY, chW * 2, botY - topY);

    // dashed borders
    ctx.setLineDash([8, 6]);
    ctx.strokeStyle = 'rgba(0,188,212,0.25)';
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(cx - chW, topY); ctx.lineTo(cx - chW, botY); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx + chW, topY); ctx.lineTo(cx + chW, botY); ctx.stroke();
    ctx.setLineDash([]);

    // directional arrows
    ctx.fillStyle = 'rgba(0,188,212,0.2)';
    const arrowSize = 8 * (W / 900);
    for (let y = topY + 40; y < botY - 20; y += 80) {
      ctx.beginPath();
      ctx.moveTo(cx, y - arrowSize);
      ctx.lineTo(cx - arrowSize * 0.6, y + arrowSize * 0.4);
      ctx.lineTo(cx + arrowSize * 0.6, y + arrowSize * 0.4);
      ctx.closePath();
      ctx.fill();
    }

    // label
    ctx.save();
    ctx.translate(cx, H * 0.50);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = 'rgba(0,188,212,0.4)';
    ctx.font = `600 ${11 * (W/900)}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText(l.label, 0, -chW - 10 * (W/900));
    ctx.restore();
  }

  function drawHarbor(t) {
    const l = LOCATIONS.harbor;
    const cx = l.nx * W;
    const cy = l.ny * H;
    const r = l.radius * (W / 900);

    ctx.fillStyle = 'rgba(102,187,106,0.06)';
    ctx.strokeStyle = 'rgba(102,187,106,0.3)';
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.roundRect(cx - r, cy - r * 0.6, r * 2, r * 1.2, 8);
    ctx.fill();
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = 'rgba(102,187,106,0.5)';
    ctx.font = `600 ${11 * (W/900)}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText(l.label, cx, cy + 4);
  }

  function drawDock() {
    const l = LOCATIONS.dock;
    const cx = l.nx * W;
    const cy = l.ny * H;
    const dw = 60 * (W / 900);
    const dh = 12 * (W / 900);

    ctx.fillStyle = 'rgba(158,158,158,0.25)';
    ctx.fillRect(0, cy - dh / 2, cx + dw, dh);

    ctx.fillStyle = 'rgba(158,158,158,0.5)';
    ctx.font = `600 ${10 * (W/900)}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText(LOCATIONS.dock.label, cx + dw * 0.3, cy - dh / 2 - 6);
  }

  function drawCompass(t) {
    const cx = W - 40;
    const cy = 44;
    const r = 18;

    ctx.strokeStyle = 'rgba(0,188,212,0.3)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();

    // N arrow
    ctx.fillStyle = 'rgba(0,188,212,0.8)';
    ctx.beginPath();
    ctx.moveTo(cx, cy - r + 3);
    ctx.lineTo(cx - 4, cy - r + 12);
    ctx.lineTo(cx + 4, cy - r + 12);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = 'rgba(0,188,212,0.7)';
    ctx.font = 'bold 10px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('N', cx, cy - r - 5);
  }

  // ---- Boat drawing ----

  function drawBoat(t) {
    ctx.save();
    ctx.translate(boat.x, boat.y);
    ctx.rotate(boat.angle);

    const L = BOAT_LEN;
    const hw = BOAT_W / 2;

    // wake trail
    if (boat.state === 'moving' || boat.speed > 0.3) {
      ctx.fillStyle = 'rgba(255,255,255,0.06)';
      for (let i = 0; i < boat.wake.length; i++) {
        const w = boat.wake[i];
        const alpha = (1 - i / boat.wake.length) * 0.12;
        ctx.fillStyle = `rgba(180,220,255,${alpha})`;
        ctx.beginPath();
        ctx.arc(w.rx, w.ry, 2 + i * 0.3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // hull
    ctx.fillStyle = '#e0e0e0';
    ctx.strokeStyle = '#b0bec5';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(L * 0.6, 0);              // bow
    ctx.lineTo(L * 0.1, -hw);
    ctx.lineTo(-L * 0.4, -hw * 0.85);
    ctx.lineTo(-L * 0.4, hw * 0.85);
    ctx.lineTo(L * 0.1, hw);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // bridge
    ctx.fillStyle = '#90a4ae';
    ctx.fillRect(-L * 0.15, -hw * 0.45, L * 0.25, hw * 0.9);

    // cabin
    ctx.fillStyle = '#00bcd4';
    ctx.fillRect(-L * 0.05, -hw * 0.3, L * 0.12, hw * 0.6);

    // anchor indicator
    if (boat.state === 'anchored') {
      const bounce = Math.sin(t * 0.003) * 2;
      ctx.fillStyle = 'rgba(255,167,38,0.9)';
      ctx.font = 'bold 14px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('⚓', 0, -hw - 8 + bounce);
    }

    ctx.restore();

    // idle glow
    if (boat.state === 'idle') {
      const pulse = 0.3 + Math.sin(t * 0.003) * 0.15;
      ctx.strokeStyle = `rgba(0,188,212,${pulse})`;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.arc(boat.x, boat.y, BOAT_LEN * 0.8, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // ---- Notification ----

  let notifText = '';
  let notifAlpha = 0;

  function showNotification(text) {
    notifText = text;
    notifAlpha = 1;
  }

  function drawNotification(t) {
    if (notifAlpha <= 0) return;
    notifAlpha -= 0.005;
    ctx.fillStyle = `rgba(0,188,212,${Math.min(notifAlpha, 0.85)})`;
    ctx.font = `600 ${14 * (W/900)}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillText(notifText, W / 2, H - 30);
  }

  // ---- Boat movement logic ----

  function lerp(a, b, t) { return a + (b - a) * t; }

  function angleLerp(a, b, t) {
    let diff = b - a;
    while (diff > Math.PI) diff -= Math.PI * 2;
    while (diff < -Math.PI) diff += Math.PI * 2;
    return a + diff * t;
  }

  function updateBoat(dt) {
    const dx = boat.targetX - boat.x;
    const dy = boat.targetY - boat.y;
    const dist = Math.sqrt(dx * dx + dy * dy);

    // Update wake trail
    if (boat.speed > 0.3) {
      boat.wake.unshift({ rx: -BOAT_LEN * 0.5, ry: (Math.random() - 0.5) * 4 });
      if (boat.wake.length > 20) boat.wake.pop();
    } else {
      if (boat.wake.length > 0) boat.wake.pop();
    }

    if (boat.state === 'moving') {
      if (dist < 5) {
        boat.state = 'idle';
        boat.speed = 0;
        showNotification('Destination reached');
        return;
      }
      const targetAngle = Math.atan2(dy, dx);
      boat.angle = angleLerp(boat.angle, targetAngle, 0.04);
      boat.speed = Math.min(dist * 0.02, 3);
      boat.x += Math.cos(boat.angle) * boat.speed;
      boat.y += Math.sin(boat.angle) * boat.speed;

    } else if (boat.state === 'rotating') {
      const angleDiff = boat.targetAngle - boat.angle;
      const absDiff = Math.abs(angleDiff);
      if (absDiff < 0.03) {
        boat.angle = boat.targetAngle;
        boat.state = 'idle';
        boat.speed = 0;
        showNotification('Turn completed');
      } else {
        boat.angle = angleLerp(boat.angle, boat.targetAngle, 0.03);
        boat.speed = 0.5;
      }

    } else if (boat.state === 'anchored') {
      boat.speed = 0;

    } else if (boat.state === 'avoiding') {
      if (dist < 8) {
        boat.state = 'idle';
        boat.speed = 0;
        showNotification('Avoidance maneuver completed');
        return;
      }
      const targetAngle = Math.atan2(dy, dx);
      boat.angle = angleLerp(boat.angle, targetAngle, 0.03);
      boat.speed = Math.min(dist * 0.015, 2.5);
      boat.x += Math.cos(boat.angle) * boat.speed;
      boat.y += Math.sin(boat.angle) * boat.speed;

    } else {
      boat.speed = lerp(boat.speed, 0, 0.05);
    }
  }

  // ---- Public action API ----

  function executeAction(action) {
    if (!action || action.action === 'none') return;

    switch (action.action) {
      case 'move_to': {
        const target = action.target && LOCATIONS[action.target] ? action.target : 'anchorage_1';
        const dest = loc(target);
        boat.targetX = dest.x + (Math.random() - 0.5) * 20;
        boat.targetY = dest.y + (Math.random() - 0.5) * 20;
        boat.state = 'moving';
        showNotification(`Navigating to ${LOCATIONS[target].label}`);
        break;
      }
      case 'anchor': {
        const target = action.target && LOCATIONS[action.target] ? action.target : 'anchorage_1';
        const dest = loc(target);
        boat.targetX = dest.x + (Math.random() - 0.5) * 15;
        boat.targetY = dest.y + (Math.random() - 0.5) * 15;
        boat.state = 'moving';
        // transition to anchored after arrival
        const checkAnchor = setInterval(() => {
          const d = Math.sqrt((boat.targetX - boat.x) ** 2 + (boat.targetY - boat.y) ** 2);
          if (d < 8) {
            boat.state = 'anchored';
            boat.speed = 0;
            showNotification(`Anchored at ${LOCATIONS[target].label}`);
            clearInterval(checkAnchor);
          }
        }, 200);
        showNotification(`Proceeding to anchor at ${LOCATIONS[target].label}`);
        break;
      }
      case 'rotate': {
        const angle = (action.angle || 180) * Math.PI / 180;
        boat.targetAngle = boat.angle + angle;
        boat.state = 'rotating';
        showNotification('Altering course 180°');
        break;
      }
      case 'avoid': {
        const perpAngle = boat.angle + Math.PI / 2;
        const offset = 80 + Math.random() * 40;
        boat.targetX = boat.x + Math.cos(perpAngle) * offset;
        boat.targetY = boat.y + Math.sin(perpAngle) * offset;
        boat.targetX = Math.max(30, Math.min(W - 30, boat.targetX));
        boat.targetY = Math.max(30, Math.min(H - 30, boat.targetY));
        boat.state = 'avoiding';
        showNotification('Executing avoidance maneuver');
        break;
      }
      case 'stop':
        boat.state = 'idle';
        boat.speed = 0;
        showNotification('Holding position');
        break;
      case 'slow':
        boat.speed = Math.max(boat.speed * 0.3, 0);
        showNotification('Reducing speed');
        break;
    }
  }

  // ---- Render loop ----

  function loop(t) {
    ctx.clearRect(0, 0, W, H);

    drawSea(t);
    drawChannel(t);
    drawDock();
    drawHarbor(t);
    drawAnchorage('anchorage_1', t);
    drawAnchorage('anchorage_2', t);
    drawAnchorage('anchorage_3', t);
    drawCompass(t);

    updateBoat(t);
    drawBoat(t);
    drawNotification(t);

    requestAnimationFrame(loop);
  }

  // ---- Public interface ----

  return { init, executeAction, showNotification };
})();
