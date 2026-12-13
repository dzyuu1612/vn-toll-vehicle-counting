import gsap from 'gsap';

const BENTO_STYLE_ID = 'vntraffic3d-bento-visuals-styles';

function ensureBentoStyles() {
  if (typeof document === 'undefined') return;
  if (document.getElementById(BENTO_STYLE_ID)) return;
  const style = document.createElement('style');
  style.id = BENTO_STYLE_ID;
  style.textContent = `
    #bentoVisionCanvas,
    #bentoTwoGateCanvas {
      display: block;
      width: 100%;
      height: 100%;
    }
    #bentoEdgeStage .speed-bar-fill {
      position: relative;
      overflow: hidden;
    }
    .bento-speed-shimmer {
      position: absolute;
      top: 0;
      bottom: 0;
      left: -45%;
      width: 42%;
      pointer-events: none;
      background: linear-gradient(
        90deg,
        rgba(255, 255, 255, 0) 0%,
        rgba(224, 242, 254, 0.55) 50%,
        rgba(255, 255, 255, 0) 100%
      );
      filter: blur(1px);
      will-change: transform;
    }
    #bentoAccuracyStage {
      position: relative;
    }
    #bentoAccuracyStage .qbar-col {
      cursor: pointer;
    }
  `;
  document.head.appendChild(style);
}

function roundRectPath(ctx, x, y, w, h, r) {
  const radius = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') {
    ctx.roundRect(x, y, w, h, radius);
  } else {
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
  }
  ctx.closePath();
}

function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function prefersReducedMotion() {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );
}

function attachResponsiveCanvas(canvas, fallbackW, fallbackH, onResize) {
  const host = canvas.parentElement || canvas;
  const ctx = canvas.getContext('2d');
  let width = fallbackW;
  let height = fallbackH;

  function measure() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = host.getBoundingClientRect ? host.getBoundingClientRect() : null;
    const rawW = (rect && rect.width) || host.clientWidth || canvas.clientWidth || fallbackW;
    const rawH = (rect && rect.height) || host.clientHeight || canvas.clientHeight || fallbackH;
    width = Math.max(Math.round(rawW), 240);
    height = Math.max(Math.round(rawH), 140);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (onResize) onResize(width, height);
  }

  let ro = null;
  if (typeof ResizeObserver !== 'undefined') {
    ro = new ResizeObserver(measure);
    ro.observe(host);
  } else {
    window.addEventListener('resize', measure);
  }
  measure();

  return {
    ctx,
    getSize: () => ({ width, height }),
    dispose: () => {
      if (ro) {
        ro.disconnect();
      } else {
        window.removeEventListener('resize', measure);
      }
    }
  };
}

function createVisibilityLoop(targetEl, reduced, renderFrame) {
  let disposed = false;
  let visible = true;
  let rafId = 0;
  let lastNow = typeof performance !== 'undefined' ? performance.now() : Date.now();
  let io = null;

  function step(now) {
    if (disposed || !visible || reduced) {
      rafId = 0;
      return;
    }
    const dt = Math.min((now - lastNow) / 1000, 0.05);
    lastNow = now;
    renderFrame(dt, false);
    rafId = window.requestAnimationFrame(step);
  }

  function start() {
    if (disposed || reduced || rafId) return;
    lastNow = typeof performance !== 'undefined' ? performance.now() : Date.now();
    rafId = window.requestAnimationFrame(step);
  }

  function stop() {
    if (rafId) {
      window.cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  const onVisChange = () => {
    if (document.hidden) {
      stop();
    } else if (visible && !reduced) {
      start();
    }
  };

  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', onVisChange);
  }

  if (!reduced && typeof IntersectionObserver !== 'undefined' && targetEl) {
    io = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        visible = Boolean(entry && entry.isIntersecting);
        if (visible && !document.hidden) {
          start();
        } else {
          stop();
        }
      },
      { threshold: 0.05 }
    );
    io.observe(targetEl);
  }

  if (reduced) {
    renderFrame(0, true);
  } else {
    start();
  }

  return {
    renderStatic: () => renderFrame(0, true),
    dispose: () => {
      disposed = true;
      stop();
      if (io) io.disconnect();
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', onVisChange);
      }
    }
  };
}

/* ============================================================================
   CARD 1: #bentoVisionCanvas - Live AI Vision Bounding-Box Scanner for VN-6
   ============================================================================ */
function mountVisionScanner(canvas) {
  if (!canvas || canvas.dataset.bentoMounted === '1') return () => {};
  canvas.dataset.bentoMounted = '1';

  const reduced = prefersReducedMotion();
  let elapsed = 0;
  let scanNorm = 0.52;
  let scanDir = 1;

  // 4 vehicles in 3 strictly separated lanes (Lane 3 shares speed & 0.50 phase offset)
  const vehicles = [
    {
      id: 'car',
      lane: 0,
      label: 'Ô tô · 68,5%',
      accent: '#38BDF8',
      fillGlow: 'rgba(56, 189, 248, 0.16)',
      w: 44,
      h: 15,
      phase: 0.24,
      speed: 0.115,
      flash: 0.35
    },
    {
      id: 'container',
      lane: 1,
      label: 'Container · 99,8%',
      accent: '#34D399',
      fillGlow: 'rgba(52, 211, 153, 0.16)',
      w: 94,
      h: 18,
      phase: 0.56,
      speed: 0.078,
      flash: 0.95
    },
    {
      id: 'moto',
      lane: 2,
      label: 'Xe máy',
      accent: '#FBBF24',
      fillGlow: 'rgba(251, 191, 36, 0.16)',
      w: 22,
      h: 9,
      phase: 0.19,
      speed: 0.092,
      flash: 0.25
    },
    {
      id: 'bus',
      lane: 2,
      label: 'Xe buýt · 71,8%',
      accent: '#818CF8',
      fillGlow: 'rgba(129, 140, 248, 0.16)',
      w: 60,
      h: 16,
      phase: 0.69,
      speed: 0.092,
      flash: 0.45
    }
  ];

  let loopCtrl = null;
  const surface = attachResponsiveCanvas(canvas, 360, 184, () => {
    if (reduced && loopCtrl) loopCtrl.renderStatic();
  });

  function drawSedan(ctx, cx, cy, w, h) {
    ctx.save();
    // Subtle road shadow
    ctx.fillStyle = 'rgba(2, 6, 23, 0.55)';
    roundRectPath(ctx, cx - w * 0.5 + 1, cy - h * 0.5 + 2.5, w, h, 6);
    ctx.fill();

    // Headlight beam cone
    const cone = ctx.createLinearGradient(cx + w * 0.48, cy, cx + w * 0.5 + 26, cy);
    cone.addColorStop(0, 'rgba(186, 230, 253, 0.34)');
    cone.addColorStop(1, 'rgba(56, 189, 248, 0)');
    ctx.fillStyle = cone;
    ctx.beginPath();
    ctx.moveTo(cx + w * 0.46, cy - h * 0.32);
    ctx.lineTo(cx + w * 0.5 + 26, cy - h * 0.72);
    ctx.lineTo(cx + w * 0.5 + 26, cy + h * 0.72);
    ctx.lineTo(cx + w * 0.46, cy + h * 0.32);
    ctx.closePath();
    ctx.fill();

    // Sleek silver-blue chassis
    const bodyGrad = ctx.createLinearGradient(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5);
    bodyGrad.addColorStop(0, '#7DD3FC');
    bodyGrad.addColorStop(0.5, '#E0F2FE');
    bodyGrad.addColorStop(1, '#38BDF8');
    ctx.fillStyle = bodyGrad;
    roundRectPath(ctx, cx - w * 0.5, cy - h * 0.5, w, h, 5.5);
    ctx.fill();

    // Panoramic dark glass cabin
    ctx.fillStyle = '#0F172A';
    roundRectPath(ctx, cx - w * 0.16, cy - h * 0.34, w * 0.42, h * 0.68, 3);
    ctx.fill();
    ctx.fillStyle = 'rgba(186, 230, 253, 0.28)';
    roundRectPath(ctx, cx - w * 0.08, cy - h * 0.25, w * 0.22, h * 0.5, 2);
    ctx.fill();

    // Crisp headlights & taillights
    ctx.fillStyle = '#F0F9FF';
    ctx.fillRect(cx + w * 0.5 - 2.2, cy - h * 0.34, 2.5, 3);
    ctx.fillRect(cx + w * 0.5 - 2.2, cy + h * 0.34 - 3, 2.5, 3);
    ctx.fillStyle = '#FB7185';
    ctx.fillRect(cx - w * 0.5, cy - h * 0.32, 2, 3);
    ctx.fillRect(cx - w * 0.5, cy + h * 0.32 - 3, 2, 3);
    ctx.restore();
  }

  function drawContainer(ctx, cx, cy, w, h) {
    ctx.save();
    const left = cx - w * 0.5;
    const right = cx + w * 0.5;
    const trailerW = w * 0.69;
    const hitchW = w * 0.06;
    const cabW = w * 0.25;
    const cabLeft = left + trailerW + hitchW;

    // Ground shadow
    ctx.fillStyle = 'rgba(2, 6, 23, 0.58)';
    roundRectPath(ctx, left + 1, cy - h * 0.5 + 2.5, w, h, 4);
    ctx.fill();

    // Headlight cone
    const cone = ctx.createLinearGradient(right, cy, right + 30, cy);
    cone.addColorStop(0, 'rgba(167, 243, 208, 0.32)');
    cone.addColorStop(1, 'rgba(52, 211, 153, 0)');
    ctx.fillStyle = cone;
    ctx.beginPath();
    ctx.moveTo(right - 1, cy - h * 0.34);
    ctx.lineTo(right + 30, cy - h * 0.78);
    ctx.lineTo(right + 30, cy + h * 0.78);
    ctx.lineTo(right - 1, cy + h * 0.34);
    ctx.closePath();
    ctx.fill();

    // Ribbed cobalt-sapphire container trailer
    const trGrad = ctx.createLinearGradient(left, cy - h * 0.5, left, cy + h * 0.5);
    trGrad.addColorStop(0, '#0EA5E9');
    trGrad.addColorStop(0.45, '#0284C7');
    trGrad.addColorStop(1, '#0369A1');
    ctx.fillStyle = trGrad;
    roundRectPath(ctx, left, cy - h * 0.5, trailerW, h, 3);
    ctx.fill();

    ctx.strokeStyle = 'rgba(224, 242, 254, 0.32)';
    ctx.lineWidth = 1;
    for (let rx = left + 7; rx < left + trailerW - 4; rx += 7) {
      ctx.beginPath();
      ctx.moveTo(rx, cy - h * 0.44);
      ctx.lineTo(rx, cy + h * 0.44);
      ctx.stroke();
    }

    // Articulated kingpin coupling
    ctx.fillStyle = '#64748B';
    ctx.fillRect(left + trailerW - 1, cy - 2.5, hitchW + 2, 5);

    // Tractor cab
    const cabGrad = ctx.createLinearGradient(cabLeft, cy - h * 0.45, right, cy + h * 0.45);
    cabGrad.addColorStop(0, '#CBD5E1');
    cabGrad.addColorStop(0.55, '#F8FAFC');
    cabGrad.addColorStop(1, '#94A3B8');
    ctx.fillStyle = cabGrad;
    roundRectPath(ctx, cabLeft, cy - h * 0.44, cabW, h * 0.88, 4);
    ctx.fill();

    // Cab windshield
    ctx.fillStyle = '#0F172A';
    roundRectPath(ctx, right - cabW * 0.42, cy - h * 0.32, cabW * 0.28, h * 0.64, 1.5);
    ctx.fill();

    // Headlights & taillights
    ctx.fillStyle = '#ECFDF5';
    ctx.fillRect(right - 2, cy - h * 0.34, 2.4, 3.2);
    ctx.fillRect(right - 2, cy + h * 0.34 - 3.2, 2.4, 3.2);
    ctx.fillStyle = '#FB7185';
    ctx.fillRect(left, cy - h * 0.34, 2, 3);
    ctx.fillRect(left, cy + h * 0.34 - 3, 2, 3);
    ctx.restore();
  }

  function drawMotorbike(ctx, cx, cy, w, h) {
    ctx.save();
    // Tiny headlight beam
    const cone = ctx.createLinearGradient(cx + w * 0.45, cy, cx + w * 0.5 + 16, cy);
    cone.addColorStop(0, 'rgba(254, 243, 199, 0.36)');
    cone.addColorStop(1, 'rgba(251, 191, 36, 0)');
    ctx.fillStyle = cone;
    ctx.beginPath();
    ctx.moveTo(cx + w * 0.4, cy - 2);
    ctx.lineTo(cx + w * 0.5 + 16, cy - 6);
    ctx.lineTo(cx + w * 0.5 + 16, cy + 6);
    ctx.lineTo(cx + w * 0.4, cy + 2);
    ctx.closePath();
    ctx.fill();

    // Compact bike body
    ctx.fillStyle = '#FBBF24';
    roundRectPath(ctx, cx - w * 0.5, cy - h * 0.34, w, h * 0.68, 3);
    ctx.fill();

    // Rider helmet dot
    ctx.fillStyle = '#FEF3C7';
    ctx.beginPath();
    ctx.arc(cx - 1, cy, h * 0.42, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#FB7185';
    ctx.fillRect(cx - w * 0.5, cy - 1.5, 2, 3);
    ctx.restore();
  }

  function drawBus(ctx, cx, cy, w, h) {
    ctx.save();
    // Shadow
    ctx.fillStyle = 'rgba(2, 6, 23, 0.55)';
    roundRectPath(ctx, cx - w * 0.5 + 1, cy - h * 0.5 + 2.5, w, h, 4.5);
    ctx.fill();

    // Headlight beam
    const cone = ctx.createLinearGradient(cx + w * 0.48, cy, cx + w * 0.5 + 24, cy);
    cone.addColorStop(0, 'rgba(199, 210, 254, 0.32)');
    cone.addColorStop(1, 'rgba(129, 140, 248, 0)');
    ctx.fillStyle = cone;
    ctx.beginPath();
    ctx.moveTo(cx + w * 0.46, cy - h * 0.34);
    ctx.lineTo(cx + w * 0.5 + 24, cy - h * 0.72);
    ctx.lineTo(cx + w * 0.5 + 24, cy + h * 0.72);
    ctx.lineTo(cx + w * 0.46, cy + h * 0.34);
    ctx.closePath();
    ctx.fill();

    // Electric indigo transit coach roof
    const busGrad = ctx.createLinearGradient(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5);
    busGrad.addColorStop(0, '#6366F1');
    busGrad.addColorStop(0.55, '#A5B4FC');
    busGrad.addColorStop(1, '#818CF8');
    ctx.fillStyle = busGrad;
    roundRectPath(ctx, cx - w * 0.5, cy - h * 0.5, w, h, 4.5);
    ctx.fill();

    // Roof AC pods & front glass
    ctx.fillStyle = 'rgba(15, 23, 42, 0.48)';
    roundRectPath(ctx, cx - w * 0.28, cy - h * 0.28, w * 0.16, h * 0.56, 2);
    ctx.fill();
    roundRectPath(ctx, cx - w * 0.04, cy - h * 0.28, w * 0.16, h * 0.56, 2);
    ctx.fill();

    ctx.fillStyle = '#0F172A';
    roundRectPath(ctx, cx + w * 0.34, cy - h * 0.38, w * 0.12, h * 0.76, 2);
    ctx.fill();

    ctx.fillStyle = '#E0E7FF';
    ctx.fillRect(cx + w * 0.5 - 2, cy - h * 0.34, 2.2, 3);
    ctx.fillRect(cx + w * 0.5 - 2, cy + h * 0.34 - 3, 2.2, 3);
    ctx.fillStyle = '#FB7185';
    ctx.fillRect(cx - w * 0.5, cy - h * 0.34, 2, 3);
    ctx.fillRect(cx - w * 0.5, cy + h * 0.34 - 3, 2, 3);
    ctx.restore();
  }

  function drawCornerBrackets(ctx, x, y, w, h, color, flash) {
    ctx.save();
    const cornerLen = Math.min(8, w * 0.24, h * 0.36);
    const alpha = 0.46 + flash * 0.54;

    // Subtle tinted detection fill
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.04 + flash * 0.12;
    roundRectPath(ctx, x, y, w, h, 3);
    ctx.fill();

    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4 + flash * 0.6;
    if (flash > 0.15) {
      ctx.shadowColor = color;
      ctx.shadowBlur = 10 * flash;
    }

    ctx.beginPath();
    // Top-left
    ctx.moveTo(x, y + cornerLen);
    ctx.lineTo(x, y);
    ctx.lineTo(x + cornerLen, y);
    // Top-right
    ctx.moveTo(x + w - cornerLen, y);
    ctx.lineTo(x + w, y);
    ctx.lineTo(x + w, y + cornerLen);
    // Bottom-right
    ctx.moveTo(x + w, y + h - cornerLen);
    ctx.lineTo(x + w, y + h);
    ctx.lineTo(x + w - cornerLen, y + h);
    // Bottom-left
    ctx.moveTo(x + cornerLen, y + h);
    ctx.lineTo(x, y + h);
    ctx.lineTo(x, y + h - cornerLen);
    ctx.stroke();
    ctx.restore();
  }

  function renderFrame(dt, isStatic) {
    const { ctx } = surface;
    const { width: w, height: h } = surface.getSize();

    if (isStatic) {
      scanNorm = 0.54;
      vehicles[0].phase = 0.26;
      vehicles[0].flash = 0.45;
      vehicles[1].phase = 0.55;
      vehicles[1].flash = 1.0;
      vehicles[2].phase = 0.20;
      vehicles[2].flash = 0.38;
      vehicles[3].phase = 0.72;
      vehicles[3].flash = 0.52;
    } else {
      elapsed += dt;
      // Smooth back-and-forth AI laser sweep (~5.2s full round-trip)
      const prevNorm = scanNorm;
      scanNorm = 0.5 + 0.45 * Math.sin(elapsed * 1.22);
      scanDir = scanNorm >= prevNorm ? 1 : -1;
    }

    // 1. Dark translucent sapphire-navy road surface (#071022)
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#071022';
    ctx.fillRect(0, 0, w, h);

    // Ambient optical sapphire/indigo sheen
    const sheen = ctx.createRadialGradient(w * 0.78, h * 0.12, 8, w * 0.78, h * 0.12, Math.max(w * 0.7, 220));
    sheen.addColorStop(0, 'rgba(56, 189, 248, 0.12)');
    sheen.addColorStop(0.55, 'rgba(99, 102, 241, 0.04)');
    sheen.addColorStop(1, 'rgba(7, 16, 34, 0)');
    ctx.fillStyle = sheen;
    ctx.fillRect(0, 0, w, h);

    // 2. Three crisp horizontal traffic lanes & soft dashed markings
    const roadTop = h * 0.13;
    const roadBottom = h * 0.94;
    const laneCenters = [h * 0.265, h * 0.555, h * 0.845];
    const dividerYs = [h * 0.41, h * 0.70];

    // Subtle elevated asphalt surface
    const roadGrad = ctx.createLinearGradient(0, roadTop, 0, roadBottom);
    roadGrad.addColorStop(0, 'rgba(15, 29, 56, 0.45)');
    roadGrad.addColorStop(0.5, 'rgba(18, 34, 66, 0.62)');
    roadGrad.addColorStop(1, 'rgba(15, 29, 56, 0.45)');
    ctx.fillStyle = roadGrad;
    ctx.fillRect(0, roadTop, w, roadBottom - roadTop);

    // Crisp shoulder borders
    ctx.strokeStyle = 'rgba(125, 211, 252, 0.18)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, roadTop);
    ctx.lineTo(w, roadTop);
    ctx.moveTo(0, roadBottom);
    ctx.lineTo(w, roadBottom);
    ctx.stroke();

    // Soft dashed lane dividers
    ctx.save();
    ctx.strokeStyle = 'rgba(186, 230, 253, 0.20)';
    ctx.lineWidth = 1;
    ctx.setLineDash([10, 12]);
    ctx.lineDashOffset = -elapsed * 10;
    for (const dy of dividerYs) {
      ctx.beginPath();
      ctx.moveTo(0, dy);
      ctx.lineTo(w, dy);
      ctx.stroke();
    }
    ctx.restore();

    const scanX = clamp(scanNorm * w, 14, w - 14);
    const wrapMargin = 62;
    const wrapSpan = w + wrapMargin * 2;
    const scale = clamp(w / 360, 0.78, 1.15);

    const pillQueue = [];

    // 3. Advance & render vehicles + corner-bracket boxes
    for (const v of vehicles) {
      if (!isStatic) {
        v.phase = (v.phase + v.speed * dt) % 1;
      }
      const cx = v.phase * wrapSpan - wrapMargin;
      const cy = laneCenters[v.lane];
      const vw = v.w * scale;
      const vh = v.h * scale;
      const boxPadX = 6;
      const boxPadY = 4;
      const bx = cx - vw * 0.5 - boxPadX;
      const by = cy - vh * 0.5 - boxPadY;
      const bw = vw + boxPadX * 2;
      const bh = vh + boxPadY * 2;

      if (!isStatic) {
        if (scanX >= bx - 4 && scanX <= bx + bw + 4) {
          v.flash = 1.0;
        } else {
          v.flash = Math.max(0, v.flash - dt * 0.55);
        }
      }

      if (v.id === 'car') drawSedan(ctx, cx, cy, vw, vh);
      else if (v.id === 'container') drawContainer(ctx, cx, cy, vw, vh);
      else if (v.id === 'moto') drawMotorbike(ctx, cx, cy, vw, vh);
      else drawBus(ctx, cx, cy, vw, vh);

      // Only draw box & pill while vehicle overlaps visible viewport
      if (bx + bw > 6 && bx < w - 6) {
        drawCornerBrackets(ctx, bx, by, bw, bh, v.accent, v.flash);
        pillQueue.push({
          cx,
          boxTop: by,
          label: v.label,
          accent: v.accent,
          flash: v.flash,
          lane: v.lane
        });
      }
    }

    // 4. Sweeping AI Laser Scanline Beam
    ctx.save();
    const trailW = 48;
    const trailStart = scanDir >= 0 ? scanX - trailW : scanX + trailW;
    const beamGrad = ctx.createLinearGradient(trailStart, 0, scanX, 0);
    beamGrad.addColorStop(0, 'rgba(56, 189, 248, 0)');
    beamGrad.addColorStop(0.65, 'rgba(56, 189, 248, 0.11)');
    beamGrad.addColorStop(1, 'rgba(56, 189, 248, 0.26)');
    ctx.fillStyle = beamGrad;
    ctx.fillRect(Math.min(trailStart, scanX), 0, trailW, h);

    // Crisp 1.5px leading laser line
    ctx.strokeStyle = '#BAE6FD';
    ctx.lineWidth = 1.5;
    ctx.shadowColor = '#38BDF8';
    ctx.shadowBlur = 12;
    ctx.beginPath();
    ctx.moveTo(scanX, 4);
    ctx.lineTo(scanX, h - 4);
    ctx.stroke();

    // Emitter reticles at scanline tips
    ctx.fillStyle = '#E0F2FE';
    ctx.beginPath();
    ctx.arc(scanX, 6, 2.2, 0, Math.PI * 2);
    ctx.arc(scanX, h - 6, 2.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // 5. Render clamped, collision-free dark-glass pill tags right above each box
    const fontSize = h < 156 ? 9 : 10;
    const pillH = h < 156 ? 15 : 17;
    ctx.save();
    ctx.font = `700 ${fontSize}px "Plus Jakarta Sans", system-ui, sans-serif`;
    ctx.textBaseline = 'middle';

    const placed = [];
    for (const p of pillQueue) {
      const textW = ctx.measureText(p.label).width;
      const pillW = Math.ceil(textW + 18);
      let px = clamp(p.cx - pillW * 0.5, 6, w - pillW - 6);
      let py = clamp(p.boxTop - pillH - 3, 4, h - pillH - 4);

      // Guard against horizontal pill collisions in the same lane
      for (const other of placed) {
        const yOverlap = Math.abs(py - other.y) < pillH - 1;
        const xOverlap = px < other.x + other.w + 4 && px + pillW + 4 > other.x;
        if (yOverlap && xOverlap) {
          if (px >= other.x) {
            px = clamp(other.x + other.w + 4, 6, w - pillW - 6);
          } else {
            px = clamp(other.x - pillW - 4, 6, w - pillW - 6);
          }
        }
      }
      placed.push({ x: px, y: py, w: pillW, h: pillH });

      const alpha = 0.72 + p.flash * 0.28;
      ctx.save();
      ctx.globalAlpha = alpha;
      // Frosted dark glass pill
      ctx.fillStyle = 'rgba(7, 16, 34, 0.90)';
      roundRectPath(ctx, px, py, pillW, pillH, 999);
      ctx.fill();

      ctx.strokeStyle = p.accent;
      ctx.lineWidth = 0.9 + p.flash * 0.6;
      if (p.flash > 0.25) {
        ctx.shadowColor = p.accent;
        ctx.shadowBlur = 8 * p.flash;
      }
      ctx.stroke();
      ctx.shadowBlur = 0;

      // Status dot
      ctx.fillStyle = p.accent;
      ctx.beginPath();
      ctx.arc(px + 7.5, py + pillH * 0.5, 2.4, 0, Math.PI * 2);
      ctx.fill();

      // Label text
      ctx.fillStyle = p.flash > 0.35 ? '#FFFFFF' : '#E2E8F0';
      ctx.textAlign = 'left';
      ctx.fillText(p.label, px + 13, py + pillH * 0.5 + 0.5);
      ctx.restore();
    }
    ctx.restore();

    // 6. Soft edge vignette blending seamlessly into surrounding glass stage
    const edgeL = ctx.createLinearGradient(0, 0, 26, 0);
    edgeL.addColorStop(0, 'rgba(7, 16, 34, 0.88)');
    edgeL.addColorStop(1, 'rgba(7, 16, 34, 0)');
    ctx.fillStyle = edgeL;
    ctx.fillRect(0, 0, 26, h);

    const edgeR = ctx.createLinearGradient(w - 26, 0, w, 0);
    edgeR.addColorStop(0, 'rgba(7, 16, 34, 0)');
    edgeR.addColorStop(1, 'rgba(7, 16, 34, 0.88)');
    ctx.fillStyle = edgeR;
    ctx.fillRect(w - 26, 0, 26, h);
  }

  loopCtrl = createVisibilityLoop(canvas, reduced, renderFrame);

  return () => {
    loopCtrl.dispose();
    surface.dispose();
    delete canvas.dataset.bentoMounted;
  };
}

/* ============================================================================
   CARD 2: #bentoTwoGateCanvas - Miniature Two-Gate Laser Corridor
   ============================================================================ */
function mountTwoGateMiniCanvas(canvas) {
  if (!canvas || canvas.dataset.bentoMounted === '1') return () => {};
  canvas.dataset.bentoMounted = '1';

  const reduced = prefersReducedMotion();
  const CYCLE = 7.5;
  let simTime = 0;
  let loopCtrl = null;

  const surface = attachResponsiveCanvas(canvas, 360, 184, () => {
    if (reduced && loopCtrl) loopCtrl.renderStatic();
  });

  function drawGlassPill(ctx, x, y, text, opts = {}) {
    const {
      align = 'left',
      fontSize = 10,
      height = 19,
      padX = 9,
      borderColor = 'rgba(148, 163, 184, 0.34)',
      textColor = '#E2E8F0',
      dotColor = null,
      glow = 0,
      bg = 'rgba(7, 16, 34, 0.88)',
      shieldIcon = false
    } = opts;

    ctx.save();
    ctx.font = `700 ${fontSize}px "Plus Jakarta Sans", system-ui, sans-serif`;
    const textW = ctx.measureText(text).width;
    const leadW = shieldIcon ? 12 : dotColor ? 9 : 0;
    const pillW = Math.ceil(textW + padX * 2 + leadW);
    const drawX = align === 'center' ? x - pillW * 0.5 : align === 'right' ? x - pillW : x;

    ctx.fillStyle = bg;
    roundRectPath(ctx, drawX, y, pillW, height, 999);
    ctx.fill();

    ctx.strokeStyle = borderColor;
    ctx.lineWidth = glow > 0.1 ? 1.3 : 1;
    if (glow > 0.05) {
      ctx.shadowColor = borderColor;
      ctx.shadowBlur = 12 * glow;
    }
    ctx.stroke();
    ctx.shadowBlur = 0;

    let textStartX = drawX + padX;
    const midY = y + height * 0.5;

    if (shieldIcon) {
      // Crisp vector shield icon (zero emoji)
      ctx.save();
      ctx.strokeStyle = '#34D399';
      ctx.fillStyle = 'rgba(52, 211, 153, 0.22)';
      ctx.lineWidth = 1.2;
      const sx = textStartX + 4;
      const sy = midY;
      ctx.beginPath();
      ctx.moveTo(sx, sy - 4.5);
      ctx.lineTo(sx + 4, sy - 2.8);
      ctx.lineTo(sx + 3.5, sy + 1.5);
      ctx.lineTo(sx, sy + 4.5);
      ctx.lineTo(sx - 3.5, sy + 1.5);
      ctx.lineTo(sx - 4, sy - 2.8);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      textStartX += 12;
    } else if (dotColor) {
      ctx.fillStyle = dotColor;
      ctx.beginPath();
      ctx.arc(textStartX + 2.5, midY, 2.6, 0, Math.PI * 2);
      ctx.fill();
      textStartX += 9;
    }

    ctx.fillStyle = textColor;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, textStartX, midY + 0.5);
    ctx.restore();
    return { x: drawX, w: pillW };
  }

  function drawCorridorCar(ctx, cx, cy, w, h, braking, shielded, exitGlow) {
    ctx.save();
    // Protective corridor halo during jitter phase
    if (shielded > 0.05) {
      ctx.strokeStyle = `rgba(52, 211, 153, ${0.42 * shielded})`;
      ctx.lineWidth = 1.3;
      roundRectPath(ctx, cx - w * 0.5 - 5, cy - h * 0.5 - 5, w + 10, h + 10, 9);
      ctx.stroke();
    }

    // Ground shadow
    ctx.fillStyle = 'rgba(2, 6, 23, 0.58)';
    roundRectPath(ctx, cx - w * 0.5 + 1.5, cy - h * 0.5 + 3, w, h, 7);
    ctx.fill();

    // Forward headlight beams
    const cone = ctx.createLinearGradient(cx + w * 0.48, cy, cx + w * 0.5 + 28, cy);
    cone.addColorStop(0, exitGlow > 0.2 ? 'rgba(110, 231, 183, 0.45)' : 'rgba(186, 230, 253, 0.36)');
    cone.addColorStop(1, 'rgba(56, 189, 248, 0)');
    ctx.fillStyle = cone;
    ctx.beginPath();
    ctx.moveTo(cx + w * 0.46, cy - h * 0.34);
    ctx.lineTo(cx + w * 0.5 + 28, cy - h * 0.78);
    ctx.lineTo(cx + w * 0.5 + 28, cy + h * 0.78);
    ctx.lineTo(cx + w * 0.46, cy + h * 0.34);
    ctx.closePath();
    ctx.fill();

    // Metallic sapphire-silver vehicle body
    const grad = ctx.createLinearGradient(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5);
    grad.addColorStop(0, '#93C5FD');
    grad.addColorStop(0.5, '#F8FAFC');
    grad.addColorStop(1, '#38BDF8');
    ctx.fillStyle = grad;
    if (exitGlow > 0.1) {
      ctx.shadowColor = '#34D399';
      ctx.shadowBlur = 14 * exitGlow;
    }
    roundRectPath(ctx, cx - w * 0.5, cy - h * 0.5, w, h, 7);
    ctx.fill();
    ctx.shadowBlur = 0;

    // Cockpit windshield
    ctx.fillStyle = '#0F172A';
    roundRectPath(ctx, cx - w * 0.14, cy - h * 0.34, w * 0.42, h * 0.68, 3.5);
    ctx.fill();

    // Headlights
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(cx + w * 0.5 - 2.5, cy - h * 0.34, 2.8, 3.6);
    ctx.fillRect(cx + w * 0.5 - 2.5, cy + h * 0.34 - 3.6, 2.8, 3.6);

    // Taillights (glow brighter when braking/jittering)
    ctx.save();
    ctx.fillStyle = braking ? '#FF4D6D' : '#FB7185';
    if (braking) {
      ctx.shadowColor = '#FB7185';
      ctx.shadowBlur = 10;
    }
    ctx.fillRect(cx - w * 0.5 - 0.5, cy - h * 0.34, 2.5, 4);
    ctx.fillRect(cx - w * 0.5 - 0.5, cy + h * 0.34 - 4, 2.5, 4);
    ctx.restore();
    ctx.restore();
  }

  function computeMotionState(p, w) {
    const gate1X = w * 0.30;
    const gate2X = w * 0.72;
    const midX = w * 0.50;
    const startX = -32;
    const endX = w + 38;

    let carX = startX;
    let braking = false;
    let phase = 'enter'; // enter | gate1 | jitter | exit | done

    const exitCrossP = 0.76;
    if (p < 0.21) {
      // Smooth entry approaching Gate 1
      const u = p / 0.21;
      const eased = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      carX = startX + (gate1X + 4 - startX) * eased;
      phase = 'enter';
    } else if (p < 0.33) {
      // Crossed Gate 1 -> glides to corridor center
      const u = (p - 0.21) / 0.12;
      const eased = 1 - Math.pow(1 - u, 2);
      carX = gate1X + 4 + (midX - (gate1X + 4)) * eased;
      phase = 'gate1';
    } else if (p < 0.69) {
      // Traffic-jam stop-and-go jitter inside middle zone (never leaves corridor)
      const u = (p - 0.33) / 0.36;
      const jitterSpan = Math.min((gate2X - gate1X) * 0.22, 24);
      const osc = Math.sin(u * Math.PI * 3.5) * jitterSpan * (1 - u * 0.25);
      carX = midX + osc;
      braking = Math.cos(u * Math.PI * 3.5) < 0.15;
      phase = 'jitter';
    } else if (p < 0.89) {
      // Accelerates cleanly across Gate 2
      const u = (p - 0.69) / 0.20;
      const eased = u * u * (3 - 2 * u);
      carX = midX + (endX - midX) * eased;
      phase = p >= exitCrossP ? 'exit' : 'jitter';
    } else {
      carX = endX;
      phase = 'done';
    }

    // Gate pulse energies (0..1)
    const gate1Pulse = p >= 0.20 && p < 0.42 ? Math.max(0, 1 - (p - 0.20) / 0.22) : 0;
    const gate2Pulse = p >= exitCrossP && p < 0.98 ? Math.max(0, 1 - (p - exitCrossP) / 0.22) : 0;
    const counted = p >= exitCrossP;

    return { gate1X, gate2X, carX, braking, phase, gate1Pulse, gate2Pulse, counted };
  }

  function renderFrame(dt, isStatic) {
    const { ctx } = surface;
    const { width: w, height: h } = surface.getSize();

    if (isStatic) {
      simTime = CYCLE * 0.80;
    } else {
      simTime = (simTime + dt) % CYCLE;
    }
    const p = simTime / CYCLE;
    const st = computeMotionState(p, w);

    // 1. Deep sapphire-navy background
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#071022';
    ctx.fillRect(0, 0, w, h);

    // Subtle luminous corner glow
    const cornerGlow = ctx.createRadialGradient(w * 0.72, h * 0.5, 6, w * 0.72, h * 0.5, w * 0.55);
    cornerGlow.addColorStop(0, st.counted ? 'rgba(52, 211, 153, 0.14)' : 'rgba(56, 189, 248, 0.09)');
    cornerGlow.addColorStop(1, 'rgba(7, 16, 34, 0)');
    ctx.fillStyle = cornerGlow;
    ctx.fillRect(0, 0, w, h);

    // Responsive vertical geometry
    const hudY = 8;
    const gatePillY = Math.round(h * 0.235);
    const roadTop = Math.round(h * 0.39);
    const roadH = Math.round(clamp(h * 0.36, 52, 72));
    const roadBottom = roadTop + roadH;
    const roadY = roadTop + roadH * 0.5;

    // 2. Single toll lane asphalt strip
    const lanePad = 10;
    ctx.fillStyle = '#0D1B33';
    roundRectPath(ctx, lanePad, roadTop, w - lanePad * 2, roadH, 10);
    ctx.fill();
    ctx.strokeStyle = 'rgba(125, 211, 252, 0.20)';
    ctx.lineWidth = 1;
    ctx.stroke();

    // Soft illuminated corridor zone between Gate 1 & Gate 2
    const corridorAlpha = st.phase === 'jitter' ? 0.11 : st.counted ? 0.09 : 0.06;
    const corrGrad = ctx.createLinearGradient(st.gate1X, 0, st.gate2X, 0);
    corrGrad.addColorStop(0, `rgba(16, 185, 129, ${corridorAlpha * 1.15})`);
    corrGrad.addColorStop(0.5, `rgba(16, 185, 129, ${corridorAlpha})`);
    corrGrad.addColorStop(1, `rgba(56, 189, 248, ${corridorAlpha * 1.15})`);
    ctx.fillStyle = corrGrad;
    ctx.fillRect(st.gate1X, roadTop + 1, st.gate2X - st.gate1X, roadH - 2);

    // Crisp center lane dashes
    ctx.save();
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.16)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([10, 12]);
    ctx.beginPath();
    ctx.moveTo(lanePad + 8, roadY);
    ctx.lineTo(w - lanePad - 8, roadY);
    ctx.stroke();
    ctx.restore();

    // Subtle corridor direction chevrons
    ctx.save();
    const chevMid = (st.gate1X + st.gate2X) * 0.5;
    for (let i = -1; i <= 1; i++) {
      const cx = chevMid + i * 16;
      const pulse = 0.16 + 0.16 * Math.sin(simTime * 3.2 - i * 0.9);
      ctx.strokeStyle = `rgba(52, 211, 153, ${pulse})`;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(cx - 3, roadY - 5);
      ctx.lineTo(cx + 2, roadY);
      ctx.lineTo(cx - 3, roadY + 5);
      ctx.stroke();
    }
    ctx.restore();

    // 3. Draw Laser Gate 1 (Emerald #10B981) & Gate 2 (Cyan #38BDF8)
    const drawLaserGate = (gx, color, coreColor, pulse) => {
      ctx.save();
      const topY = roadTop - 6;
      const botY = roadBottom + 6;

      // Vertical expanding ripple wave along the gate when triggered
      if (pulse > 0.02) {
        const spread = (1 - pulse) * 26;
        const rippleGrad = ctx.createLinearGradient(gx - spread - 6, 0, gx + spread + 6, 0);
        rippleGrad.addColorStop(0, 'rgba(16, 185, 129, 0)');
        rippleGrad.addColorStop(0.5, color);
        rippleGrad.addColorStop(1, 'rgba(56, 189, 248, 0)');
        ctx.globalAlpha = pulse * 0.34;
        ctx.fillStyle = rippleGrad;
        ctx.fillRect(gx - spread - 6, topY - 4, (spread + 6) * 2, botY - topY + 8);

        // Concentric pulse ring from lane center
        ctx.globalAlpha = pulse * 0.72;
        ctx.strokeStyle = coreColor;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(gx, roadY, 6 + (1 - pulse) * 28, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Main glowing laser curtain
      ctx.globalAlpha = 1;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2 + pulse * 1.4;
      ctx.shadowColor = color;
      ctx.shadowBlur = 10 + pulse * 14;
      ctx.beginPath();
      ctx.moveTo(gx, topY);
      ctx.lineTo(gx, botY);
      ctx.stroke();

      // Inner bright core
      ctx.strokeStyle = coreColor;
      ctx.lineWidth = 1;
      ctx.shadowBlur = 0;
      ctx.beginPath();
      ctx.moveTo(gx, topY);
      ctx.lineTo(gx, botY);
      ctx.stroke();

      // Laser emitter nodes
      ctx.fillStyle = coreColor;
      ctx.beginPath();
      ctx.arc(gx, topY, 2.8, 0, Math.PI * 2);
      ctx.arc(gx, botY, 2.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    };

    drawLaserGate(st.gate1X, '#10B981', '#A7F3D0', st.gate1Pulse);
    drawLaserGate(st.gate2X, '#38BDF8', '#E0F2FE', st.gate2Pulse);

    // 4. Vehicle traversing the corridor
    const carW = clamp(w * 0.135, 42, 54);
    const carH = clamp(roadH * 0.36, 18, 24);
    const shielded = st.phase === 'jitter' ? 1 : 0;
    drawCorridorCar(ctx, st.carX, roadY, carW, carH, st.braking, shielded, st.gate2Pulse);

    // 5. Gate Labels directly above Gate 1 & Gate 2
    const gateFont = w < 300 ? 9 : 10;
    drawGlassPill(ctx, st.gate1X, gatePillY, 'Cổng Vào', {
      align: 'center',
      fontSize: gateFont,
      height: 18,
      padX: 8,
      borderColor: st.gate1Pulse > 0.1 ? '#34D399' : 'rgba(16, 185, 129, 0.45)',
      textColor: '#A7F3D0',
      dotColor: '#10B981',
      glow: st.gate1Pulse
    });

    drawGlassPill(ctx, st.gate2X, gatePillY, 'Cổng Ra', {
      align: 'center',
      fontSize: gateFont,
      height: 18,
      padX: 8,
      borderColor: st.gate2Pulse > 0.1 ? '#7DD3FC' : 'rgba(56, 189, 248, 0.45)',
      textColor: '#BAE6FD',
      dotColor: '#38BDF8',
      glow: st.gate2Pulse
    });

    // 6. Top HUD Row: Left dynamic phase status pill + Right counter badge (guaranteed zero overlap)
    const hudFont = w < 305 ? 9 : 10;
    let statusText = 'Xe tiến vào làn';
    let statusBorder = 'rgba(148, 163, 184, 0.32)';
    let statusColor = '#CBD5E1';
    let statusDot = '#94A3B8';
    let statusShield = false;
    let statusGlow = 0;

    if (st.phase === 'gate1') {
      statusText = '1. Đã qua Cổng Vào';
      statusBorder = 'rgba(52, 211, 153, 0.72)';
      statusColor = '#A7F3D0';
      statusDot = '#10B981';
      statusGlow = st.gate1Pulse;
    } else if (st.phase === 'jitter') {
      statusText = 'Rung lắc · Không đếm trùng';
      statusBorder = 'rgba(251, 191, 36, 0.65)';
      statusColor = '#FEF3C7';
      statusDot = null;
      statusShield = true;
      statusGlow = 0.45;
    } else if (st.phase === 'exit' || st.phase === 'done') {
      statusText = '2. Đã qua Cổng Ra';
      statusBorder = 'rgba(56, 189, 248, 0.78)';
      statusColor = '#E0F2FE';
      statusDot = '#38BDF8';
      statusGlow = st.gate2Pulse;
    }

    drawGlassPill(ctx, 8, hudY, statusText, {
      align: 'left',
      fontSize: hudFont,
      height: 20,
      padX: 8,
      borderColor: statusBorder,
      textColor: statusColor,
      dotColor: statusDot,
      shieldIcon: statusShield,
      glow: statusGlow
    });

    const countText = st.counted ? 'Đếm chuẩn: +1' : 'Đếm chuẩn: 0';
    drawGlassPill(ctx, w - 8, hudY, countText, {
      align: 'right',
      fontSize: hudFont,
      height: 20,
      padX: 9,
      borderColor: st.counted ? '#34D399' : 'rgba(148, 163, 184, 0.28)',
      textColor: st.counted ? '#ECFDF5' : '#94A3B8',
      bg: st.counted ? 'rgba(6, 78, 59, 0.72)' : 'rgba(7, 16, 34, 0.88)',
      dotColor: st.counted ? '#34D399' : '#475569',
      glow: st.counted ? 0.55 + st.gate2Pulse * 0.65 : 0
    });

    // 7. Subtle bottom corridor footer caption
    ctx.save();
    ctx.font = '600 9.5px "Plus Jakarta Sans", system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(148, 163, 184, 0.78)';
    const footerY = Math.min(h - 12, roadBottom + Math.max(14, (h - roadBottom) * 0.5));
    ctx.fillText(
      st.phase === 'jitter'
        ? 'Vùng đệm 2 Cổng Ảo đang khóa trạng thái xe'
        : 'Chỉ cộng +1 khi xe đi trọn từ Cổng Vào qua Cổng Ra',
      w * 0.5,
      footerY
    );
    ctx.restore();
  }

  loopCtrl = createVisibilityLoop(canvas, reduced, renderFrame);

  return () => {
    loopCtrl.dispose();
    surface.dispose();
    delete canvas.dataset.bentoMounted;
  };
}

/* ============================================================================
   CARD 3: #bentoGrowthStage - Exact On-Path SVG Bezier Comet + Peak Node Halo
   ============================================================================ */
function mountCard3GrowthStage() {
  const stage = document.getElementById('bentoGrowthStage');
  if (!stage || stage.dataset.bentoMounted === '1') return () => {};
  stage.dataset.bentoMounted = '1';

  const reduced = prefersReducedMotion();
  const curve = document.getElementById('bentoGrowthCurve') || stage.querySelector('path');
  const comet = stage.querySelector('.growth-comet');
  const cometHalo = stage.querySelector('.growth-comet-halo');
  const peakHalos = Array.from(
    stage.querySelectorAll('.growth-peak-halo, .growth-peak-ring, .growth-node-peak-halo')
  );
  const peakNodes = Array.from(stage.querySelectorAll('.growth-node.is-peak, .growth-peak-node'));

  const tweens = [];
  let loopCtrl = null;

  function placeOnCurve(el, pt) {
    if (!el || !pt) return;
    const tag = (el.tagName || '').toLowerCase();
    if (tag === 'circle' || tag === 'ellipse') {
      el.setAttribute('cx', pt.x.toFixed(2));
      el.setAttribute('cy', pt.y.toFixed(2));
    } else if (tag === 'g' || tag === 'path' || tag === 'rect') {
      el.setAttribute('transform', `translate(${pt.x.toFixed(2)} ${pt.y.toFixed(2)})`);
    } else {
      el.style.transform = `translate(${pt.x.toFixed(2)}px, ${pt.y.toFixed(2)}px)`;
    }
  }

  if (curve && typeof curve.getTotalLength === 'function' && typeof curve.getPointAtLength === 'function') {
    const CYCLE_SEC = 3.4;
    let tAcc = 0;

    const updateComet = (dt, isStatic) => {
      const totalLen = curve.getTotalLength();
      if (!totalLen || !Number.isFinite(totalLen)) return;

      if (isStatic) {
        const pt = curve.getPointAtLength(totalLen * 0.78);
        placeOnCurve(comet, pt);
        placeOnCurve(cometHalo, pt);
        if (comet) comet.style.opacity = '1';
        if (cometHalo) cometHalo.style.opacity = '0.55';
        return;
      }

      tAcc = (tAcc + dt) % CYCLE_SEC;
      const raw = tAcc / CYCLE_SEC;
      // Smooth glide over 0..0.82, gentle dwell & fade at peak 0.82..1.0
      let u = 0;
      let alpha = 1;
      if (raw < 0.82) {
        const n = raw / 0.82;
        u = n < 0.5 ? 2 * n * n : 1 - Math.pow(-2 * n + 2, 2) / 2;
        alpha = n < 0.08 ? n / 0.08 : 1;
      } else {
        u = 1;
        alpha = Math.max(0, 1 - (raw - 0.82) / 0.18);
      }

      const pt = curve.getPointAtLength(clamp(u, 0, 1) * totalLen);
      placeOnCurve(comet, pt);
      placeOnCurve(cometHalo, pt);
      if (comet) comet.style.opacity = alpha.toFixed(3);
      if (cometHalo) cometHalo.style.opacity = (alpha * 0.55).toFixed(3);
    };

    loopCtrl = createVisibilityLoop(stage, reduced, updateComet);
  }

  // Gentle breathing halo on peak node
  if (!reduced) {
    const haloTargets = peakHalos.length > 0 ? peakHalos : peakNodes;
    for (const el of haloTargets) {
      const cx = el.getAttribute('cx');
      const cy = el.getAttribute('cy');
      const originProps = cx && cy ? { svgOrigin: `${cx} ${cy}` } : { transformOrigin: '50% 50%' };
      tweens.push(
        gsap.fromTo(
          el,
          { scale: 0.94, opacity: 0.45, ...originProps },
          {
            scale: 1.48,
            opacity: 0.95,
            duration: 1.85,
            repeat: -1,
            yoyo: true,
            ease: 'sine.inOut',
            ...originProps
          }
        )
      );
    }
  }

  return () => {
    if (loopCtrl) loopCtrl.dispose();
    for (const tw of tweens) tw.kill();
    delete stage.dataset.bentoMounted;
  };
}

/* ============================================================================
   CARD 4: #bentoEdgeStage - Rotating Gauge Highlight Ring + Shimmer Speed Bars
   ============================================================================ */
function mountCard4EdgeStage() {
  const stage = document.getElementById('bentoEdgeStage');
  if (!stage || stage.dataset.bentoMounted === '1') return () => {};
  stage.dataset.bentoMounted = '1';

  const reduced = prefersReducedMotion();
  const tweens = [];
  const injectedNodes = [];

  if (!reduced) {
    // 1. Precision continuous rotation on SVG circular gauge highlight ring (.gauge-arc-glow)
    const gaugeRings = Array.from(stage.querySelectorAll('.gauge-arc-glow'));
    for (const ring of gaugeRings) {
      let cx = ring.getAttribute('cx');
      let cy = ring.getAttribute('cy');
      if ((!cx || !cy) && ring.ownerSVGElement) {
        const vb = ring.ownerSVGElement.viewBox && ring.ownerSVGElement.viewBox.baseVal;
        if (vb && vb.width > 0 && vb.height > 0) {
          cx = String(vb.x + vb.width * 0.5);
          cy = String(vb.y + vb.height * 0.5);
        }
      }
      const originProps = cx && cy ? { svgOrigin: `${cx} ${cy}` } : { transformOrigin: '50% 50%' };
      tweens.push(
        gsap.to(ring, {
          rotation: 360,
          duration: 7.2,
          repeat: -1,
          ease: 'none',
          ...originProps
        })
      );
    }

    // 2. Subtle sweeping specular shimmer across horizontal throughput speed bars (.speed-bar-fill)
    const speedBars = Array.from(stage.querySelectorAll('.speed-bar-fill'));
    speedBars.forEach((bar, idx) => {
      let shimmer = bar.querySelector('.speed-shimmer, .bento-speed-shimmer');
      if (!shimmer) {
        shimmer = document.createElement('span');
        shimmer.className = 'bento-speed-shimmer';
        shimmer.setAttribute('aria-hidden', 'true');
        bar.appendChild(shimmer);
        injectedNodes.push(shimmer);
      }
      tweens.push(
        gsap.fromTo(
          shimmer,
          { xPercent: -120, opacity: 0.0 },
          {
            xPercent: 340,
            opacity: 0.9,
            duration: 2.15,
            delay: idx * 0.42,
            repeat: -1,
            repeatDelay: 1.05,
            ease: 'power1.inOut'
          }
        )
      );
    });
  }

  return () => {
    for (const tw of tweens) tw.kill();
    for (const node of injectedNodes) {
      if (node.parentNode) node.parentNode.removeChild(node);
    }
    delete stage.dataset.bentoMounted;
  };
}

/* ============================================================================
   CARD 5: #bentoAccuracyStage - Interactive Hover/Click Bars + Floating Tip
   ============================================================================ */
function mountCard5AccuracyStage() {
  const stage = document.getElementById('bentoAccuracyStage');
  if (!stage || stage.dataset.bentoMounted === '1') return () => {};
  stage.dataset.bentoMounted = '1';

  const cols = Array.from(stage.querySelectorAll('.qbar-col'));
  const tipEl = document.getElementById('qbarFloatingTip') || stage.querySelector('.qbar-floating-tip');

  if (cols.length === 0) {
    return () => {
      delete stage.dataset.bentoMounted;
    };
  }

  const reduced = prefersReducedMotion();
  const cleanups = [];
  const defaultCol = cols.find((c) => c.classList.contains('is-active')) || cols[0];
  const defaultTipHtml = tipEl ? tipEl.innerHTML : '';
  let activeCol = defaultCol;
  let ro = null;

  function formatTipContent(col) {
    if (!tipEl) return;

    const tipNameEl = tipEl.querySelector('.qbar-tip-name, .tip-model');
    const tipScoreEl = tipEl.querySelector('.qbar-tip-score, .tip-val');

    if (col === defaultCol && defaultTipHtml && !(tipNameEl && tipScoreEl)) {
      tipEl.innerHTML = defaultTipHtml;
      return;
    }

    const explicitTip = col.getAttribute('data-tip');
    const rank = col.getAttribute('data-rank') || '';
    const model =
      col.getAttribute('data-model') ||
      col.getAttribute('data-label') ||
      col.getAttribute('data-name') ||
      (col.querySelector('.qbar-label') ? col.querySelector('.qbar-label').textContent.trim() : '');
    const score =
      col.getAttribute('data-score') ||
      col.getAttribute('data-map') ||
      col.getAttribute('data-value') ||
      (col.querySelector('.qbar-val') ? col.querySelector('.qbar-val').textContent.trim() : '');

    if (tipNameEl && tipScoreEl && (model || score)) {
      tipNameEl.textContent = rank ? `${rank} ${model}`.trim() : model;
      tipScoreEl.textContent = score;
      return;
    }

    if (explicitTip) {
      tipEl.textContent = explicitTip;
      return;
    }

    if (model && score) {
      const normalizedScore = score.includes('%') ? score : `${score}%`;
      const prefix = rank ? `${rank} ` : '';
      tipEl.textContent = `${prefix}${model} (${normalizedScore})`;
    } else if (col === defaultCol && defaultTipHtml) {
      tipEl.innerHTML = defaultTipHtml;
    }
  }

  function positionTip(col, immediate) {
    if (!tipEl || !col) return;
    const stageRect = stage.getBoundingClientRect();
    const colRect = col.getBoundingClientRect();
    if (!stageRect.width || !colRect.width) return;

    const anchorEl =
      col.querySelector('.qbar-bar, .qbar-pillar, .qbar-fill, .qbar-track') || col;
    const anchorRect = anchorEl.getBoundingClientRect();

    const tipW = tipEl.offsetWidth || 130;
    const tipH = tipEl.offsetHeight || 26;
    const rawCenterX = colRect.left - stageRect.left + colRect.width * 0.5;
    const clampedCenterX = clamp(rawCenterX, tipW * 0.5 + 6, Math.max(tipW * 0.5 + 6, stageRect.width - tipW * 0.5 - 6));

    const anchorTop = anchorRect.top - stageRect.top;
    const clampedTop = clamp(anchorTop - tipH - 8, 4, Math.max(4, stageRect.height - tipH - 4));

    tipEl.style.right = 'auto';
    if (immediate || reduced) {
      gsap.set(tipEl, {
        xPercent: -50,
        left: clampedCenterX,
        top: clampedTop,
        opacity: 1
      });
    } else {
      gsap.to(tipEl, {
        xPercent: -50,
        left: clampedCenterX,
        top: clampedTop,
        opacity: 1,
        duration: 0.28,
        ease: 'power3.out',
        overwrite: 'auto'
      });
    }
  }

  function setActiveColumn(col, immediate = false) {
    if (!col) return;
    activeCol = col;
    for (const c of cols) {
      const isMatch = c === col;
      c.classList.toggle('is-active', isMatch);
      c.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
    }
    formatTipContent(col);
    positionTip(col, immediate);
  }

  for (const col of cols) {
    const onEnter = () => setActiveColumn(col, false);
    const onClick = () => setActiveColumn(col, false);
    const onFocus = () => setActiveColumn(col, false);
    col.addEventListener('mouseenter', onEnter);
    col.addEventListener('click', onClick);
    col.addEventListener('focus', onFocus);
    cleanups.push(() => {
      col.removeEventListener('mouseenter', onEnter);
      col.removeEventListener('click', onClick);
      col.removeEventListener('focus', onFocus);
    });
  }

  const onStageLeave = () => setActiveColumn(defaultCol, false);
  stage.addEventListener('mouseleave', onStageLeave);
  cleanups.push(() => stage.removeEventListener('mouseleave', onStageLeave));

  if (typeof ResizeObserver !== 'undefined') {
    ro = new ResizeObserver(() => positionTip(activeCol, true));
    ro.observe(stage);
  } else {
    const onWinResize = () => positionTip(activeCol, true);
    window.addEventListener('resize', onWinResize);
    cleanups.push(() => window.removeEventListener('resize', onWinResize));
  }

  // Initial sync after layout settles
  setActiveColumn(defaultCol, true);
  if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
    window.requestAnimationFrame(() => positionTip(activeCol, true));
  }

  return () => {
    if (ro) ro.disconnect();
    for (const fn of cleanups) fn();
    if (tipEl) gsap.killTweensOf(tipEl);
    delete stage.dataset.bentoMounted;
  };
}

export function bindBentoStageAnimations() {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return { dispose: () => {} };
  }
  ensureBentoStyles();
  const disposers = [
    mountCard3GrowthStage(),
    mountCard4EdgeStage(),
    mountCard5AccuracyStage()
  ];
  return {
    dispose: () => {
      for (const fn of disposers) {
        if (typeof fn === 'function') fn();
      }
    }
  };
}

export function mountBentoVisuals() {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return { dispose: () => {} };
  }
  ensureBentoStyles();

  const visionCanvas = document.getElementById('bentoVisionCanvas');
  const twoGateCanvas = document.getElementById('bentoTwoGateCanvas');

  const disposers = [
    mountVisionScanner(visionCanvas),
    mountTwoGateMiniCanvas(twoGateCanvas),
    mountCard3GrowthStage(),
    mountCard4EdgeStage(),
    mountCard5AccuracyStage()
  ];

  return {
    dispose: () => {
      for (const fn of disposers) {
        if (typeof fn === 'function') fn();
      }
    }
  };
}
