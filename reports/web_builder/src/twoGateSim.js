const SIM_STYLE_ID = 'vntraffic3d-twogatesim-styles';

function ensureSimStyles() {
  if (typeof document === 'undefined') return;
  const existing = document.getElementById(SIM_STYLE_ID);
  if (existing) existing.remove();
  const style = document.createElement('style');
  style.id = SIM_STYLE_ID;
  style.textContent = `
    .tgsim-root {
      display: flex;
      flex-direction: column;
      gap: 12px;
      width: 100%;
      font-family: "Plus Jakarta Sans", "Bricolage Grotesque", system-ui, sans-serif;
      color: #F8FAFC;
    }
    .tgsim-toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    .tgsim-btn-group {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .tgsim-btn {
      appearance: none;
      border: 1px solid rgba(148, 163, 184, 0.25);
      background: rgba(15, 23, 42, 0.72);
      color: #E2E8F0;
      padding: 8px 18px;
      border-radius: 999px;
      font-family: inherit;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      backdrop-filter: blur(8px);
      box-shadow: 0 4px 14px rgba(2, 6, 23, 0.35);
      transition: all 150ms ease;
    }
    .tgsim-btn:hover {
      border-color: rgba(125, 211, 252, 0.55);
      background: rgba(30, 41, 59, 0.85);
      color: #FFFFFF;
    }
    .tgsim-btn.is-active {
      background: #FFFFFF;
      border-color: #FFFFFF;
      color: #050814;
      font-weight: 700;
      box-shadow: 0 0 22px rgba(125, 211, 252, 0.42);
    }
    .tgsim-btn-replay {
      border-color: rgba(125, 211, 252, 0.34);
      background: rgba(15, 23, 42, 0.72);
      color: #7DD3FC;
    }
    .tgsim-btn-replay:hover {
      background: rgba(30, 58, 138, 0.45);
      border-color: #7DD3FC;
      color: #FFFFFF;
    }
    .tgsim-canvas-wrap {
      position: relative;
      width: 100%;
      height: 332px;
      border-radius: 14px;
      overflow: hidden;
      border: 1px solid rgba(125, 211, 252, 0.26);
      background: #070E1F;
      box-shadow: 0 12px 34px rgba(2, 6, 23, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .tgsim-canvas {
      display: block;
      width: 100%;
      height: 100%;
    }
  `;
  document.head.appendChild(style);
}

export function mountTwoGateSim(containerEl) {
  if (!containerEl) {
    throw new Error('mountTwoGateSim requires a valid container element');
  }
  ensureSimStyles();
  containerEl.innerHTML = '';

  const root = document.createElement('div');
  root.className = 'tgsim-root';

  const toolbar = document.createElement('div');
  toolbar.className = 'tgsim-toolbar';

  const modeGroup = document.createElement('div');
  modeGroup.className = 'tgsim-btn-group';

  const btnJam = document.createElement('button');
  btnJam.type = 'button';
  btnJam.className = 'tgsim-btn is-active';
  btnJam.textContent = 'Kẹt xe trước barie';

  const btnContainer = document.createElement('button');
  btnContainer.type = 'button';
  btnContainer.className = 'tgsim-btn';
  btnContainer.textContent = 'Xe đầu kéo Container 16m';

  const btnReplay = document.createElement('button');
  btnReplay.type = 'button';
  btnReplay.className = 'tgsim-btn tgsim-btn-replay';
  btnReplay.textContent = 'Chạy lại';

  modeGroup.appendChild(btnJam);
  modeGroup.appendChild(btnContainer);
  toolbar.appendChild(modeGroup);
  toolbar.appendChild(btnReplay);

  const canvasWrap = document.createElement('div');
  canvasWrap.className = 'tgsim-canvas-wrap';
  const canvas = document.createElement('canvas');
  canvas.className = 'tgsim-canvas';
  canvasWrap.appendChild(canvas);

  root.appendChild(toolbar);
  root.appendChild(canvasWrap);
  containerEl.appendChild(root);

  const ctx = canvas.getContext('2d');
  let mode = 'jam'; // 'jam' | 'container'
  let simTime = 0;
  let disposed = false;
  let rafId = 0;
  let lastNow = performance.now();

  const CYCLE_JAM = 10.5;
  const CYCLE_CONTAINER = 8.5;

  function setMode(nextMode) {
    mode = nextMode === 'container' ? 'container' : 'jam';
    simTime = 0;
    btnJam.classList.toggle('is-active', mode === 'jam');
    btnContainer.classList.toggle('is-active', mode === 'container');
  }

  function replay() {
    simTime = 0;
  }

  btnJam.addEventListener('click', () => setMode('jam'));
  btnContainer.addEventListener('click', () => setMode('container'));
  btnReplay.addEventListener('click', replay);

  function resizeCanvas() {
    if (disposed) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(canvasWrap.clientWidth || 640, 320);
    const h = Math.max(canvasWrap.clientHeight || 332, 240);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  let resizeObserver = null;
  if (typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(resizeCanvas);
    resizeObserver.observe(canvasWrap);
  } else {
    window.addEventListener('resize', resizeCanvas);
  }
  resizeCanvas();

  function drawRoundRect(x, y, w, h, r) {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    ctx.closePath();
  }

  function drawCar(cx, cy, w, h, bodyColor) {
    ctx.save();
    // Soft ground shadow
    ctx.fillStyle = 'rgba(15, 23, 42, 0.28)';
    drawRoundRect(cx - w / 2 + 2, cy - h / 2 + 3, w, h, 6);
    ctx.fill();

    ctx.fillStyle = bodyColor;
    drawRoundRect(cx - w / 2, cy - h / 2, w, h, 6);
    ctx.fill();

    // Windshield
    ctx.fillStyle = '#0F172A';
    drawRoundRect(cx + w * 0.08, cy - h * 0.36, w * 0.24, h * 0.72, 3);
    ctx.fill();

    // Headlights (right = forward)
    ctx.fillStyle = '#FEF9C3';
    ctx.fillRect(cx + w / 2 - 3, cy - h * 0.34, 4, 5);
    ctx.fillRect(cx + w / 2 - 3, cy + h * 0.34 - 5, 4, 5);

    // Taillights (left = rear)
    ctx.fillStyle = '#EF4444';
    ctx.fillRect(cx - w / 2 - 1, cy - h * 0.34, 3, 5);
    ctx.fillRect(cx - w / 2 - 1, cy + h * 0.34 - 5, 3, 5);
    ctx.restore();
  }

  function drawContainerRig(frontX, cy, tractorW, gapW, trailerW, h) {
    ctx.save();
    const trailerLeft = frontX - tractorW - gapW - trailerW;

    // Ground shadow
    ctx.fillStyle = 'rgba(15, 23, 42, 0.28)';
    drawRoundRect(trailerLeft + 2, cy - h / 2 + 3, tractorW + gapW + trailerW, h, 5);
    ctx.fill();

    // Trailer (rear, left)
    ctx.fillStyle = '#0284C7';
    drawRoundRect(trailerLeft, cy - h / 2, trailerW, h, 4);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
    ctx.lineWidth = 1;
    for (let x = trailerLeft + 10; x < trailerLeft + trailerW - 6; x += 10) {
      ctx.beginPath();
      ctx.moveTo(x, cy - h / 2 + 2);
      ctx.lineTo(x, cy + h / 2 - 2);
      ctx.stroke();
    }

    // Coupling bar
    ctx.fillStyle = '#94A3B8';
    ctx.fillRect(trailerLeft + trailerW, cy - 3, gapW, 6);

    // Tractor cab (front, right)
    const tractorLeft = frontX - tractorW;
    ctx.fillStyle = '#F8FAFC';
    drawRoundRect(tractorLeft, cy - h * 0.46, tractorW, h * 0.92, 5);
    ctx.fill();

    ctx.fillStyle = '#0F172A';
    ctx.fillRect(frontX - 10, cy - h * 0.34, 7, h * 0.68);

    // Headlights
    ctx.fillStyle = '#FEF9C3';
    ctx.fillRect(frontX - 2, cy - h * 0.34, 4, 5);
    ctx.fillRect(frontX - 2, cy + h * 0.34 - 5, 4, 5);
    ctx.restore();
  }

  // Normalized X position [0..1] for jam mode: oscillates 3 times over line (0.44), then passes exit (0.68)
  function getJamPosition(t) {
    const p = (t % CYCLE_JAM) / CYCLE_JAM;
    if (p < 0.16) return 0.1 + (p / 0.16) * 0.38;
    if (p < 0.28) return 0.48 - ((p - 0.16) / 0.12) * 0.1;
    if (p < 0.40) return 0.38 + ((p - 0.28) / 0.12) * 0.12;
    if (p < 0.52) return 0.50 - ((p - 0.40) / 0.12) * 0.11;
    if (p < 0.64) return 0.39 + ((p - 0.52) / 0.12) * 0.12;
    if (p < 0.90) return 0.51 + ((p - 0.64) / 0.26) * 0.42;
    return 0.93;
  }

  function renderFrame() {
    const w = canvasWrap.clientWidth || 640;
    const h = canvasWrap.clientHeight || 332;
    const halfW = w * 0.5;

    // Luminous Aurion/Quantix Midnight-Sapphire canvas background (#070E1F)
    ctx.fillStyle = '#070E1F';
    ctx.fillRect(0, 0, w, h);

    // Subtle icy-blue & indigo optical corner flares
    const flareL = ctx.createRadialGradient(0, 0, 8, 0, 0, Math.max(w * 0.42, 220));
    flareL.addColorStop(0, 'rgba(56, 189, 248, 0.18)');
    flareL.addColorStop(0.55, 'rgba(56, 189, 248, 0.05)');
    flareL.addColorStop(1, 'rgba(7, 14, 31, 0)');
    ctx.fillStyle = flareL;
    ctx.fillRect(0, 0, w, h);

    const flareR = ctx.createRadialGradient(w, 0, 8, w, 0, Math.max(w * 0.42, 220));
    flareR.addColorStop(0, 'rgba(129, 140, 248, 0.16)');
    flareR.addColorStop(0.55, 'rgba(52, 211, 153, 0.05)');
    flareR.addColorStop(1, 'rgba(7, 14, 31, 0)');
    ctx.fillStyle = flareR;
    ctx.fillRect(0, 0, w, h);

    // Subtle luminous vertical center divider
    ctx.strokeStyle = 'rgba(125, 211, 252, 0.22)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(halfW, 14);
    ctx.lineTo(halfW, h - 14);
    ctx.stroke();

    const roadY = h * 0.52;
    const roadH = 78;

    const drawHalf = (xOff, isRight) => {
      const pad = 18;
      const innerW = halfW - pad * 2;

      // High-contrast Vietnamese panel header
      ctx.font = '800 13px "Plus Jakarta Sans", "Bricolage Grotesque", system-ui, sans-serif';
      ctx.fillStyle = isRight ? '#34D399' : '#FB7185';
      ctx.textAlign = 'left';
      ctx.fillText(
        isRight ? '2 CỔNG ẢO MỚI (Đếm chuẩn xác)' : '1 VẠCH CŨ (Dễ đếm trùng)',
        xOff + pad,
        30
      );

      // Crisp slate-navy asphalt lane strip (#132038)
      ctx.fillStyle = '#132038';
      drawRoundRect(xOff + pad, roadY - roadH / 2, innerW, roadH, 10);
      ctx.fill();
      ctx.strokeStyle = 'rgba(125, 211, 252, 0.24)';
      ctx.lineWidth = 1.2;
      ctx.stroke();

      // Vivid pure-white dashed lane center
      ctx.save();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.92)';
      ctx.lineWidth = 2;
      ctx.setLineDash([12, 10]);
      ctx.beginPath();
      ctx.moveTo(xOff + pad + 10, roadY);
      ctx.lineTo(xOff + pad + innerW - 10, roadY);
      ctx.stroke();
      ctx.restore();

      if (!isRight) {
        // Glowing crimson single counting line (#FB7185) at 44%
        const lineX = xOff + pad + innerW * 0.44;
        ctx.save();
        ctx.shadowColor = 'rgba(251, 113, 133, 0.8)';
        ctx.shadowBlur = 12;
        ctx.strokeStyle = '#FB7185';
        ctx.lineWidth = 3.5;
        ctx.beginPath();
        ctx.moveTo(lineX, roadY - roadH / 2 - 12);
        ctx.lineTo(lineX, roadY + roadH / 2 + 12);
        ctx.stroke();
        ctx.restore();

        ctx.font = '700 10.5px "Plus Jakarta Sans", system-ui, sans-serif';
        ctx.fillStyle = '#FDA4AF';
        ctx.textAlign = 'center';
        ctx.fillText('1 VẠCH ĐẾM', lineX, roadY - roadH / 2 - 18);
      } else {
        // Two-Gate: Glowing Emerald Entry (#34D399) + Buffer + Glowing Cyan Exit (#38BDF8)
        const entryX = xOff + pad + innerW * 0.44;
        const exitX = xOff + pad + innerW * 0.68;

        ctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
        ctx.fillRect(entryX, roadY - roadH / 2, exitX - entryX, roadH);

        ctx.save();
        ctx.shadowColor = 'rgba(52, 211, 153, 0.85)';
        ctx.shadowBlur = 12;
        ctx.strokeStyle = '#34D399';
        ctx.lineWidth = 3.5;
        ctx.beginPath();
        ctx.moveTo(entryX, roadY - roadH / 2 - 12);
        ctx.lineTo(entryX, roadY + roadH / 2 + 12);
        ctx.stroke();

        ctx.shadowColor = 'rgba(56, 189, 248, 0.85)';
        ctx.strokeStyle = '#38BDF8';
        ctx.lineWidth = 3.5;
        ctx.beginPath();
        ctx.moveTo(exitX, roadY - roadH / 2 - 12);
        ctx.lineTo(exitX, roadY + roadH / 2 + 12);
        ctx.stroke();
        ctx.restore();

        ctx.font = '700 10.5px "Plus Jakarta Sans", system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillStyle = '#6EE7B7';
        ctx.fillText('CỔNG VÀO', entryX, roadY - roadH / 2 - 18);
        ctx.fillStyle = '#7DD3FC';
        ctx.fillText('CỔNG RA', exitX, roadY - roadH / 2 - 18);
      }

      const cardY = h - 76;
      const cardH = 58;

      if (mode === 'jam') {
        const p = (simTime % CYCLE_JAM) / CYCLE_JAM;
        const normX = getJamPosition(simTime);
        const carX = xOff + pad + innerW * normX;
        const barrierX = xOff + pad + innerW * 0.62;
        const barrierOpen = p >= 0.64;

        // Draw toll barrier
        ctx.save();
        ctx.shadowColor = barrierOpen ? 'rgba(52, 211, 153, 0.65)' : 'rgba(251, 113, 133, 0.65)';
        ctx.shadowBlur = 8;
        ctx.strokeStyle = barrierOpen ? '#34D399' : '#FB7185';
        ctx.lineWidth = 4.5;
        ctx.beginPath();
        if (barrierOpen) {
          ctx.moveTo(barrierX, roadY - roadH / 2);
          ctx.lineTo(barrierX + 18, roadY - roadH / 2 - 20);
        } else {
          ctx.moveTo(barrierX, roadY - roadH / 2);
          ctx.lineTo(barrierX, roadY + roadH / 2);
        }
        ctx.stroke();
        ctx.restore();

        drawCar(carX, roadY, 44, 24, '#38BDF8');

        // Bounding box around car
        ctx.strokeStyle = isRight ? '#34D399' : '#FB7185';
        ctx.lineWidth = 2;
        ctx.strokeRect(carX - 25, roadY - 15, 50, 30);

        if (!isRight) {
          let wrongCount = 0;
          if (p >= 0.13) wrongCount = 1;
          if (p >= 0.35) wrongCount = 2;
          if (p >= 0.59) wrongCount = 3;

          const isErr = wrongCount > 1;
          ctx.fillStyle = isErr ? 'rgba(76, 12, 32, 0.82)' : 'rgba(10, 18, 36, 0.88)';
          drawRoundRect(xOff + pad, cardY, innerW, cardH, 10);
          ctx.fill();
          ctx.strokeStyle = isErr ? 'rgba(251, 113, 133, 0.72)' : 'rgba(125, 211, 252, 0.25)';
          ctx.lineWidth = 1.4;
          ctx.stroke();

          ctx.font = '800 15px "Plus Jakarta Sans", system-ui, sans-serif';
          ctx.textAlign = 'left';
          ctx.fillStyle = isErr ? '#FDA4AF' : '#FFFFFF';
          const countLabel =
            wrongCount >= 3
              ? 'Đếm: 1 -> 2 -> 3  SAI! (Đếm trùng)'
              : wrongCount === 2
              ? 'Đếm: 1 -> 2  SAI! (Đếm trùng)'
              : `Đếm: ${wrongCount} xe`;
          ctx.fillText(countLabel, xOff + pad + 14, cardY + 24);

          ctx.font = '500 11.5px "Plus Jakarta Sans", system-ui, sans-serif';
          ctx.fillStyle = '#CBD5E1';
          ctx.fillText('Xe nhích qua lại 1 vạch bị tính lặp nhiều lần', xOff + pad + 14, cardY + 44);
        } else {
          const passedExit = normX >= 0.68;
          const inBuffer = normX >= 0.44 && !passedExit;

          ctx.fillStyle = passedExit
            ? 'rgba(6, 54, 42, 0.84)'
            : inBuffer
            ? 'rgba(15, 35, 74, 0.86)'
            : 'rgba(10, 18, 36, 0.88)';
          drawRoundRect(xOff + pad, cardY, innerW, cardH, 10);
          ctx.fill();
          ctx.strokeStyle = passedExit
            ? 'rgba(52, 211, 153, 0.75)'
            : inBuffer
            ? 'rgba(56, 189, 248, 0.72)'
            : 'rgba(125, 211, 252, 0.25)';
          ctx.lineWidth = 1.4;
          ctx.stroke();

          ctx.font = '800 15px "Plus Jakarta Sans", system-ui, sans-serif';
          ctx.textAlign = 'left';
          ctx.fillStyle = passedExit ? '#6EE7B7' : '#7DD3FC';
          ctx.fillText(
            passedExit ? 'Đếm: +1 XE  CHUẨN 100%' : 'Đếm: 0  (Chờ qua Cổng Ra)',
            xOff + pad + 14,
            cardY + 24
          );

          ctx.font = '500 11.5px "Plus Jakarta Sans", system-ui, sans-serif';
          ctx.fillStyle = '#CBD5E1';
          ctx.fillText(
            passedExit
              ? 'Đã qua đủ 2 cổng, chống đếm trùng tuyệt đối'
              : inBuffer
              ? 'Xe đang chờ trong vùng đệm giữa 2 cổng'
              : 'Xe đang tiến vào Cổng Vào...',
            xOff + pad + 14,
            cardY + 44
          );
        }
      } else {
        // Container 16m mode
        const p = (simTime % CYCLE_CONTAINER) / CYCLE_CONTAINER;
        const frontNorm = 0.24 + p * 0.72;
        const frontX = xOff + pad + innerW * frontNorm;
        const tractorW = 28;
        const gapW = 8;
        const trailerW = 68;
        const rigH = 28;
        const trailerLeft = frontX - tractorW - gapW - trailerW;

        drawContainerRig(frontX, roadY, tractorW, gapW, trailerW, rigH);

        if (!isRight) {
          // Split into 2 glowing crimson boxes
          ctx.strokeStyle = '#FB7185';
          ctx.lineWidth = 2.2;
          ctx.strokeRect(trailerLeft - 3, roadY - rigH / 2 - 4, trailerW + 6, rigH + 8);
          ctx.strokeRect(frontX - tractorW - 3, roadY - rigH / 2 - 4, tractorW + 6, rigH + 8);

          ctx.font = '700 10px "Plus Jakarta Sans", system-ui, sans-serif';
          ctx.fillStyle = '#FECDD3';
          ctx.textAlign = 'center';
          ctx.fillText('Xe tải #2', trailerLeft + trailerW / 2, roadY - rigH / 2 - 8);
          ctx.fillText('Xe tải #1', frontX - tractorW / 2, roadY - rigH / 2 - 8);

          const lineX = xOff + pad + innerW * 0.44;
          const tractorCrossed = frontX - tractorW / 2 >= lineX;
          const trailerCrossed = trailerLeft + trailerW / 2 >= lineX;
          const splitCount = (tractorCrossed ? 1 : 0) + (trailerCrossed ? 1 : 0);

          const isErr = splitCount >= 2;
          ctx.fillStyle = isErr ? 'rgba(76, 12, 32, 0.82)' : 'rgba(10, 18, 36, 0.88)';
          drawRoundRect(xOff + pad, cardY, innerW, cardH, 10);
          ctx.fill();
          ctx.strokeStyle = isErr ? 'rgba(251, 113, 133, 0.72)' : 'rgba(125, 211, 252, 0.25)';
          ctx.lineWidth = 1.4;
          ctx.stroke();

          ctx.font = '800 15px "Plus Jakarta Sans", system-ui, sans-serif';
          ctx.textAlign = 'left';
          ctx.fillStyle = isErr ? '#FDA4AF' : '#FFFFFF';
          ctx.fillText(
            isErr ? 'Đếm nhầm: 2 XE TẢI! (Bị tách khung)' : `Đếm: ${splitCount} (Tách đầu kéo + thùng)`,
            xOff + pad + 14,
            cardY + 24
          );

          ctx.font = '500 11.5px "Plus Jakarta Sans", system-ui, sans-serif';
          ctx.fillStyle = '#CBD5E1';
          ctx.fillText('Hệ thống cũ tách đầu kéo và thùng container thành 2 xe', xOff + pad + 14, cardY + 44);
        } else {
          // Fused into 1 vivid emerald/cyan merged box
          const totalW = tractorW + gapW + trailerW;
          ctx.strokeStyle = '#34D399';
          ctx.lineWidth = 2.4;
          ctx.strokeRect(trailerLeft - 4, roadY - rigH / 2 - 5, totalW + 8, rigH + 10);

          ctx.font = '700 10px "Plus Jakarta Sans", system-ui, sans-serif';
          ctx.fillStyle = '#A7F3D0';
          ctx.textAlign = 'center';
          ctx.fillText('Đầu kéo Container (Đã gộp 1 xe)', trailerLeft + totalW / 2, roadY - rigH / 2 - 9);

          const exitX = xOff + pad + innerW * 0.68;
          const centerRigX = trailerLeft + totalW / 2;
          const passedExit = centerRigX >= exitX;

          ctx.fillStyle = passedExit ? 'rgba(6, 54, 42, 0.84)' : 'rgba(15, 35, 74, 0.86)';
          drawRoundRect(xOff + pad, cardY, innerW, cardH, 10);
          ctx.fill();
          ctx.strokeStyle = passedExit ? 'rgba(52, 211, 153, 0.75)' : 'rgba(56, 189, 248, 0.72)';
          ctx.lineWidth = 1.4;
          ctx.stroke();

          ctx.font = '800 15px "Plus Jakarta Sans", system-ui, sans-serif';
          ctx.textAlign = 'left';
          ctx.fillStyle = passedExit ? '#6EE7B7' : '#7DD3FC';
          ctx.fillText(
            passedExit ? 'Đếm: +1 ĐẦU KÉO CONTAINER (Chuẩn 100%)' : 'Quy tắc gộp VN-6: 1 Khung Hợp Nhất',
            xOff + pad + 14,
            cardY + 24
          );

          ctx.font = '500 11.5px "Plus Jakarta Sans", system-ui, sans-serif';
          ctx.fillStyle = '#CBD5E1';
          ctx.fillText('Tự động hợp nhất đầu kéo và rơ-moóc thành đúng 1 xe', xOff + pad + 14, cardY + 44);
        }
      }
    };

    drawHalf(0, false);
    drawHalf(halfW, true);
  }

  const prefersReducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function tick(now) {
    if (disposed) return;
    rafId = requestAnimationFrame(tick);
    const dt = Math.min(Math.max((now - lastNow) / 1000, 0.001), 0.05);
    lastNow = now;
    if (!prefersReducedMotion) {
      simTime += dt;
    } else {
      simTime = 6.2;
    }
    renderFrame();
  }

  rafId = requestAnimationFrame(tick);

  return {
    setMode,
    replay,
    dispose() {
      disposed = true;
      cancelAnimationFrame(rafId);
      if (resizeObserver) resizeObserver.disconnect();
      else window.removeEventListener('resize', resizeCanvas);
      containerEl.innerHTML = '';
    }
  };
}
