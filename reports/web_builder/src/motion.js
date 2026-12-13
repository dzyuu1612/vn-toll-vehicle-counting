import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import Lenis from 'lenis';
import { bindBentoStageAnimations } from './bentoVisuals.js';

gsap.registerPlugin(ScrollTrigger);

function formatKpiValue(val, decimals, prefix, suffix) {
  const fixed = decimals > 0 ? val.toFixed(decimals) : Math.round(val).toLocaleString('en-US');
  return `${prefix}${fixed}${suffix}`;
}

function safePathLength(el, fallback = 160) {
  if (el && typeof el.getTotalLength === 'function') {
    try {
      const len = el.getTotalLength();
      if (Number.isFinite(len) && len > 0) return len;
    } catch (_) {
      // Fallback for detached or mock SVG nodes
    }
  }
  return fallback;
}

function getSvgViewBox(svg) {
  if (!svg) return { x: 0, y: 0, width: 360, height: 180 };
  if (svg.viewBox && svg.viewBox.baseVal && svg.viewBox.baseVal.width > 0) {
    const vb = svg.viewBox.baseVal;
    return { x: vb.x, y: vb.y, width: vb.width, height: vb.height };
  }
  const raw = typeof svg.getAttribute === 'function' ? svg.getAttribute('viewBox') : null;
  if (raw) {
    const parts = raw.trim().split(/[\s,]+/).map(Number);
    if (parts.length === 4 && parts.every(Number.isFinite) && parts[2] > 0) {
      return { x: parts[0], y: parts[1], width: parts[2], height: parts[3] };
    }
  }
  return { x: 0, y: 0, width: 360, height: 180 };
}

function isSvgElement(el) {
  return Boolean(
    el &&
      (el.namespaceURI === 'http://www.w3.org/2000/svg' ||
        el.ownerSVGElement ||
        /^(svg|g|path|circle|ellipse|rect|line|polygon|polyline)$/i.test(el.tagName || ''))
  );
}

function getElementOrigin(el, allowSvgViewBoxCenter = false) {
  if (!el || typeof el.getAttribute !== 'function') {
    return { transformOrigin: '50% 50%' };
  }
  const explicitOrigin = el.getAttribute('data-origin');
  if (explicitOrigin) return { svgOrigin: explicitOrigin };

  const dataCx = el.getAttribute('data-cx');
  const dataCy = el.getAttribute('data-cy');
  if (dataCx !== null && dataCy !== null) {
    return { svgOrigin: `${dataCx} ${dataCy}` };
  }

  if (isSvgElement(el)) {
    const cx = el.getAttribute('cx');
    const cy = el.getAttribute('cy');
    if (cx !== null && cy !== null) {
      return { svgOrigin: `${cx} ${cy}` };
    }
    if (allowSvgViewBoxCenter) {
      const svg = el.ownerSVGElement || (typeof el.closest === 'function' ? el.closest('svg') : null);
      if (svg) {
        const vb = getSvgViewBox(svg);
        return { svgOrigin: `${(vb.x + vb.width * 0.5).toFixed(2)} ${(vb.y + vb.height * 0.5).toFixed(2)}` };
      }
    }
  }

  return { transformOrigin: '50% 50%' };
}

function parseSvgDashParams(el, pathLen, defaultFraction = 0.22, minDash = 18, maxDash = 38) {
  const attrDash = el && typeof el.getAttribute === 'function' ? el.getAttribute('stroke-dasharray') : null;
  if (attrDash) {
    const parts = attrDash.trim().split(/[\s,]+/).map(Number).filter(Number.isFinite);
    if (parts.length >= 2 && parts[0] > 0) {
      return { packetLen: parts[0], gapLen: parts[1], setDash: false };
    }
  }
  const packetLen = Math.max(minDash, Math.min(maxDash, pathLen * defaultFraction));
  const gapLen = Math.max(pathLen + packetLen + 24, 140);
  return { packetLen, gapLen, setDash: true };
}

function getSvgCoordX(el) {
  if (!el || typeof el.getAttribute !== 'function') return null;
  for (const attr of ['data-x', 'cx', 'x1', 'x']) {
    const raw = el.getAttribute(attr);
    if (raw !== null && raw !== '') {
      const n = parseFloat(raw);
      if (Number.isFinite(n)) return n;
    }
  }
  if (typeof el.querySelector === 'function') {
    const child = el.querySelector('line, circle, rect');
    if (child) {
      for (const attr of ['cx', 'x1', 'x']) {
        const raw = child.getAttribute(attr);
        if (raw !== null && raw !== '') {
          const n = parseFloat(raw);
          if (Number.isFinite(n)) return n;
        }
      }
    }
  }
  return null;
}

function initCard1PcbMotion(activeTweens) {
  const traces = Array.from(document.querySelectorAll('.pcb-trace-flow, .pcb-packet'));
  const chipRings = Array.from(document.querySelectorAll('.pcb-chip-ring'));
  const pills = Array.from(document.querySelectorAll('.pcb-node-pill'));
  const matchedPills = new Set();

  traces.forEach((trace, idx) => {
    const pathLen = safePathLength(trace, 160);
    const { packetLen, gapLen, setDash } = parseSvgDashParams(trace, pathLen, 0.22, 16, 36);

    if (setDash) {
      gsap.set(trace, { strokeDasharray: `${packetLen.toFixed(1)} ${gapLen.toFixed(1)}` });
    }

    const tl = gsap.timeline({ repeat: -1, delay: idx * 0.34 });
    tl.fromTo(
      trace,
      { strokeDashoffset: packetLen, opacity: 0.92 },
      { strokeDashoffset: -pathLen, opacity: 1, duration: 2.1, ease: 'power1.inOut' },
      0
    );
    tl.to(trace, { opacity: 0.85, duration: 0.65, ease: 'none' }, 2.1);

    const traceNodeKey = typeof trace.getAttribute === 'function' ? trace.getAttribute('data-node') : null;
    let targetPill = null;
    if (traceNodeKey) {
      targetPill = pills.find((p) => p.getAttribute('data-node') === traceNodeKey) || null;
    }
    if (!targetPill && idx < pills.length) {
      targetPill = pills[idx];
    }

    if (targetPill) {
      matchedPills.add(targetPill);
      tl.to(
        targetPill,
        {
          scale: 1.045,
          y: -1.5,
          filter: 'brightness(1.24)',
          duration: 0.28,
          ease: 'power2.out'
        },
        1.62
      );
      tl.to(
        targetPill,
        {
          scale: 1,
          y: 0,
          filter: 'brightness(1)',
          duration: 0.48,
          ease: 'power2.inOut'
        },
        1.92
      );
    }

    activeTweens.push(tl);
  });

  const unmatchedPills = pills.filter((p) => !matchedPills.has(p));
  if (unmatchedPills.length > 0) {
    activeTweens.push(
      gsap.to(unmatchedPills, {
        scale: 1.035,
        filter: 'brightness(1.18)',
        duration: 1.15,
        stagger: { each: 0.28, repeat: -1, yoyo: true },
        ease: 'sine.inOut'
      })
    );
  }

  chipRings.forEach((ring, idx) => {
    const origin = getElementOrigin(ring, false);
    activeTweens.push(
      gsap.fromTo(
        ring,
        { scale: 0.96, opacity: 0.55, ...origin },
        {
          scale: 1.09,
          opacity: 1,
          duration: 2.3,
          delay: idx * 0.35,
          repeat: -1,
          yoyo: true,
          ease: 'sine.inOut',
          ...origin
        }
      )
    );
  });
}

function initCard2TwoGateMotion(activeTweens) {
  const sweeps = Array.from(document.querySelectorAll('.tg-radar-sweep'));
  for (const sweep of sweeps) {
    const origin = getElementOrigin(sweep, true);
    activeTweens.push(
      gsap.to(sweep, {
        rotation: 360,
        duration: 9.5,
        repeat: -1,
        ease: 'none',
        ...origin
      })
    );
  }

  const pulses = Array.from(document.querySelectorAll('.tg-vehicle-pulse'));
  for (const pulse of pulses) {
    const stage =
      (typeof pulse.closest === 'function' &&
        pulse.closest('.bento-stage, .bento-visual, .tg-stage, .bento-card')) ||
      document;
    const gateIn = stage.querySelector('.tg-gate-in');
    const gateOut = stage.querySelector('.tg-gate-out');
    const gateFlashes = Array.from(stage.querySelectorAll('.tg-gate-flash'));
    const countPop = stage.querySelector('.tg-count-pop');

    const svgMode = isSvgElement(pulse);
    const pulseOrigin = getElementOrigin(pulse, false);

    let posStart;
    let posIn;
    let posCenter;
    let posOut;
    let posEnd;

    if (svgMode) {
      const svg = pulse.ownerSVGElement || (typeof pulse.closest === 'function' ? pulse.closest('svg') : null);
      const vb = getSvgViewBox(svg);
      const baseX = getSvgCoordX(pulse) ?? 0;
      const rawInX = getSvgCoordX(gateIn);
      const rawOutX = getSvgCoordX(gateOut);
      const inX = rawInX !== null ? rawInX : vb.x + vb.width * 0.28;
      const outX = rawOutX !== null ? rawOutX : vb.x + vb.width * 0.72;
      const centerX = (inX + outX) * 0.5;
      const span = Math.max(40, Math.abs(outX - inX));
      const leftEdgeX = Math.min(baseX, Math.max(vb.x + 14, inX - span * 0.45));
      const rightEdgeX = Math.min(vb.x + vb.width - 14, outX + span * 0.45);

      posStart = { x: leftEdgeX - baseX };
      posIn = { x: inX - baseX };
      posCenter = { x: centerX - baseX };
      posOut = { x: outX - baseX };
      posEnd = { x: rightEdgeX - baseX };
    } else {
      const readPct = (el, fallback) => {
        if (!el) return fallback;
        const dataPos = typeof el.getAttribute === 'function' ? el.getAttribute('data-pos') : null;
        if (dataPos && dataPos.trim().endsWith('%')) return dataPos.trim();
        if (el.style && typeof el.style.left === 'string' && el.style.left.trim().endsWith('%')) {
          return el.style.left.trim();
        }
        return fallback;
      };
      const inPct = readPct(gateIn, '28%');
      const outPct = readPct(gateOut, '72%');
      const midPct = `${((parseFloat(inPct) + parseFloat(outPct)) * 0.5).toFixed(1)}%`;
      posStart = { left: '6%' };
      posIn = { left: inPct };
      posCenter = { left: midPct };
      posOut = { left: outPct };
      posEnd = { left: '94%' };
    }

    const inTargets = [gateIn, gateFlashes[0]].filter(Boolean);
    const outTargets = [gateOut, gateFlashes[1] || (gateFlashes.length === 1 ? gateFlashes[0] : null)].filter(Boolean);

    const tl = gsap.timeline({ repeat: -1, repeatDelay: 0.65 });
    tl.set(pulse, { ...posStart, opacity: 0, scale: 0.72, ...pulseOrigin }, 0);
    if (countPop) {
      tl.set(countPop, { opacity: 0, y: 8, scale: 0.74 }, 0);
    }

    // 1. Enter smoothly from left -> Entry Gate
    tl.to(pulse, { opacity: 1, scale: 1, duration: 0.24, ease: 'power2.out' }, 0);
    tl.to(pulse, { ...posIn, duration: 0.92, ease: 'power1.inOut' }, 0);

    // 2. Entry Gate emerald flash
    if (inTargets.length > 0) {
      tl.to(
        inTargets,
        {
          opacity: 1,
          filter: 'brightness(1.85) drop-shadow(0 0 10px rgba(16,185,129,0.95))',
          duration: 0.16,
          ease: 'power2.out'
        },
        0.90
      );
      tl.to(
        inTargets,
        {
          filter: 'brightness(1) drop-shadow(0 0 0px rgba(16,185,129,0))',
          duration: 0.45,
          ease: 'power2.out'
        },
        1.08
      );
    }

    // 3. Glide to Center Core & brief lock pulse
    tl.to(pulse, { ...posCenter, duration: 0.62, ease: 'power2.out' }, 0.92);
    tl.to(pulse, { scale: 1.28, duration: 0.22, ease: 'sine.inOut' }, 1.54);
    tl.to(pulse, { scale: 1.0, duration: 0.26, ease: 'sine.inOut' }, 1.76);

    // 4. Accelerate across Exit Gate -> cyan/amber flash
    tl.to(pulse, { ...posOut, duration: 0.70, ease: 'power2.in' }, 2.02);
    if (outTargets.length > 0) {
      tl.to(
        outTargets,
        {
          opacity: 1,
          filter: 'brightness(1.9) drop-shadow(0 0 12px rgba(56,189,248,0.95))',
          duration: 0.16,
          ease: 'power2.out'
        },
        2.70
      );
      tl.to(
        outTargets,
        {
          filter: 'brightness(1) drop-shadow(0 0 0px rgba(56,189,248,0))',
          duration: 0.50,
          ease: 'power2.out'
        },
        2.88
      );
    }

    // 5. +1 crisp fade/scale pulse & clean exit
    tl.to(pulse, { ...posEnd, duration: 0.68, ease: 'power2.out' }, 2.72);
    tl.to(pulse, { opacity: 0, scale: 0.65, duration: 0.34, ease: 'power2.in' }, 3.06);

    if (countPop) {
      tl.to(countPop, { opacity: 1, y: -4, scale: 1.12, duration: 0.28, ease: 'back.out(2.2)' }, 2.74);
      tl.to(countPop, { scale: 1.0, y: -6, duration: 0.45, ease: 'power2.out' }, 3.02);
      tl.to(countPop, { opacity: 0, y: -12, scale: 0.92, duration: 0.38, ease: 'power2.in' }, 3.47);
    }

    activeTweens.push(tl);
  }
}

function initCard3SparklineMotion(activeTweens) {
  const starPins = Array.from(document.querySelectorAll('.spark-star-pin'));
  for (const pin of starPins) {
    const origin = getElementOrigin(pin, false);
    activeTweens.push(
      gsap.fromTo(
        pin,
        { scale: 0.96, rotation: 0, opacity: 0.86, ...origin },
        {
          scale: 1.18,
          rotation: 22,
          opacity: 1,
          duration: 2.35,
          repeat: -1,
          yoyo: true,
          ease: 'sine.inOut',
          ...origin
        }
      )
    );
  }

  const glowLines = Array.from(document.querySelectorAll('.spark-line-glow'));
  for (const line of glowLines) {
    const pathLen = safePathLength(line, 320);
    const { packetLen, gapLen, setDash } = parseSvgDashParams(line, pathLen, 0.24, 28, 68);
    if (setDash) {
      gsap.set(line, { strokeDasharray: `${packetLen.toFixed(1)} ${gapLen.toFixed(1)}` });
    }
    activeTweens.push(
      gsap.fromTo(
        line,
        { strokeDashoffset: packetLen, opacity: 0.95 },
        {
          strokeDashoffset: -pathLen,
          opacity: 1,
          duration: 2.5,
          repeat: -1,
          repeatDelay: 0.95,
          ease: 'power1.inOut'
        }
      )
    );
  }

  const tracers = Array.from(document.querySelectorAll('.spark-tracer'));
  for (const tracer of tracers) {
    if (glowLines.includes(tracer)) continue;
    const tag = (tracer.tagName || '').toLowerCase();
    if (tag === 'path' || tag === 'polyline') {
      const pathLen = safePathLength(tracer, 320);
      const { packetLen, gapLen, setDash } = parseSvgDashParams(tracer, pathLen, 0.24, 28, 68);
      if (setDash) {
        gsap.set(tracer, { strokeDasharray: `${packetLen.toFixed(1)} ${gapLen.toFixed(1)}` });
      }
      activeTweens.push(
        gsap.fromTo(
          tracer,
          { strokeDashoffset: packetLen, opacity: 0.95 },
          {
            strokeDashoffset: -pathLen,
            opacity: 1,
            duration: 2.5,
            repeat: -1,
            repeatDelay: 0.95,
            ease: 'power1.inOut'
          }
        )
      );
    } else {
      const svg = tracer.ownerSVGElement || (typeof tracer.closest === 'function' ? tracer.closest('svg') : null);
      const guidePath = svg && (svg.querySelector('.spark-line-glow') || svg.querySelector('path'));
      if (guidePath && typeof guidePath.getTotalLength === 'function' && typeof guidePath.getPointAtLength === 'function') {
        const proxy = { p: 0 };
        activeTweens.push(
          gsap.to(proxy, {
            p: 1,
            duration: 2.6,
            repeat: -1,
            repeatDelay: 0.85,
            ease: 'power1.inOut',
            onUpdate: () => {
              try {
                const total = guidePath.getTotalLength();
                if (!total || !Number.isFinite(total)) return;
                const pt = guidePath.getPointAtLength(proxy.p * total);
                if (tag === 'circle' || tag === 'ellipse') {
                  tracer.setAttribute('cx', pt.x.toFixed(2));
                  tracer.setAttribute('cy', pt.y.toFixed(2));
                } else {
                  tracer.setAttribute('transform', `translate(${pt.x.toFixed(2)} ${pt.y.toFixed(2)})`);
                }
              } catch (_) {
                // Ignore detached SVG updates
              }
            }
          })
        );
      }
    }
  }

  const sparkDots = Array.from(document.querySelectorAll('.spark-dot'));
  sparkDots.forEach((dot, idx) => {
    const origin = getElementOrigin(dot, false);
    activeTweens.push(
      gsap.to(dot, {
        scale: 1.32,
        opacity: 1,
        duration: 1.3,
        delay: idx * 0.28,
        repeat: -1,
        yoyo: true,
        ease: 'sine.inOut',
        ...origin
      })
    );
  });
}

function initCard4WaveMotion(activeTweens, interactionCleanups) {
  let waveCards = Array.from(document.querySelectorAll('.bento-wave-card'));
  const fallbackToDoc = waveCards.length === 0 && Boolean(document.querySelector('.wave-bar, .wave-core-ring'));
  if (fallbackToDoc) {
    waveCards = [document];
  }

  for (const card of waveCards) {
    const bars = Array.from(card.querySelectorAll('.wave-bar'));
    const coreRings = Array.from(card.querySelectorAll('.wave-core-ring'));
    let waveTl = null;

    if (bars.length > 0) {
      let barOrigin = '50% 100%';
      const firstBar = bars[0];
      const anchorAttr = typeof firstBar.getAttribute === 'function' ? firstBar.getAttribute('data-anchor') : null;
      if (anchorAttr === 'center') {
        barOrigin = '50% 50%';
      } else if (
        firstBar.parentElement &&
        typeof window.getComputedStyle === 'function' &&
        window.getComputedStyle(firstBar.parentElement).alignItems === 'center'
      ) {
        barOrigin = '50% 50%';
      }

      waveTl = gsap.timeline();
      waveTl.fromTo(
        bars,
        { scaleY: 0.44, opacity: 0.72, transformOrigin: barOrigin },
        {
          scaleY: 1.18,
          opacity: 1,
          duration: 0.92,
          stagger: { each: 0.055, from: 'center', repeat: -1, yoyo: true },
          ease: 'sine.inOut',
          transformOrigin: barOrigin
        },
        0
      );
      activeTweens.push(waveTl);
    }

    coreRings.forEach((ring, idx) => {
      const origin = getElementOrigin(ring, false);
      activeTweens.push(
        gsap.to(ring, {
          opacity: 0.98,
          duration: 2.2,
          delay: idx * 0.3,
          repeat: -1,
          yoyo: true,
          ease: 'sine.inOut',
          ...origin
        })
      );
    });

    if (card !== document) {
      const onEnter = () => {
        if (waveTl) {
          gsap.to(waveTl, { timeScale: 1.8, duration: 0.4, ease: 'power2.out', overwrite: 'auto' });
        }
        if (coreRings.length > 0) {
          gsap.to(coreRings, {
            scale: 1.07,
            filter: 'brightness(1.32) drop-shadow(0 0 18px rgba(56,189,248,0.72))',
            duration: 0.35,
            ease: 'power2.out',
            overwrite: 'auto'
          });
        }
      };

      const onLeave = () => {
        if (waveTl) {
          gsap.to(waveTl, { timeScale: 1.0, duration: 0.6, ease: 'power2.out', overwrite: 'auto' });
        }
        if (coreRings.length > 0) {
          gsap.to(coreRings, {
            scale: 1.0,
            filter: 'brightness(1) drop-shadow(0 0 6px rgba(56,189,248,0.22))',
            duration: 0.55,
            ease: 'power2.out',
            overwrite: 'auto'
          });
        }
      };

      card.addEventListener('mouseenter', onEnter);
      card.addEventListener('mouseleave', onLeave);
      interactionCleanups.push(() => {
        card.removeEventListener('mouseenter', onEnter);
        card.removeEventListener('mouseleave', onLeave);
        if (waveTl) gsap.killTweensOf(waveTl);
        if (coreRings.length > 0) gsap.killTweensOf(coreRings);
      });
    }
  }
}

function initCard5QuantixBars(interactionCleanups, reduced) {
  let stages = Array.from(document.querySelectorAll('.quantix-bars-stage'));
  if (stages.length === 0) {
    const looseCols = Array.from(document.querySelectorAll('.quantix-bar-col'));
    if (looseCols.length > 0) {
      const seenParents = new Set();
      stages = [];
      for (const col of looseCols) {
        const parent = col.parentElement || document;
        if (!seenParents.has(parent)) {
          seenParents.add(parent);
          stages.push(parent);
        }
      }
    }
  }

  for (const stage of stages) {
    const cols = Array.from(stage.querySelectorAll('.quantix-bar-col'));
    if (cols.length === 0) continue;

    const defaultCol =
      cols.find((c) => c.classList.contains('is-active')) ||
      cols.find((c) =>
        /rt-detr/i.test(
          `${c.getAttribute('data-model') || ''} ${c.getAttribute('data-label') || ''} ${c.textContent || ''}`
        )
      ) ||
      cols[cols.length - 1];

    let activeCol = null;

    const activateCol = (targetCol, animate) => {
      if (!targetCol) return;
      const changed = targetCol !== activeCol;
      activeCol = targetCol;

      for (const c of cols) {
        const isMatch = c === targetCol;
        c.classList.toggle('is-active', isMatch);
        c.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
      }

      if (animate && changed && !reduced) {
        const pillar = targetCol.querySelector('.quantix-bar-pill, .quantix-bar-fill, .quantix-bar') || targetCol;
        gsap.fromTo(
          pillar,
          { scaleY: 0.93, transformOrigin: '50% 100%' },
          { scaleY: 1, duration: 0.42, ease: 'back.out(2.4)', overwrite: 'auto' }
        );
        const tip = targetCol.querySelector('.quantix-bar-tip, .quantix-tooltip');
        if (tip) {
          gsap.fromTo(
            tip,
            { y: 5, scale: 0.94 },
            { y: 0, scale: 1, duration: 0.28, ease: 'back.out(2.0)', overwrite: 'auto' }
          );
        }
      }
    };

    activateCol(defaultCol, false);

    for (const col of cols) {
      if (!col.hasAttribute('tabindex')) {
        col.setAttribute('tabindex', '0');
      }
      const onEnter = () => activateCol(col, true);
      const onFocus = () => activateCol(col, true);
      const onClick = () => activateCol(col, true);
      const onKeyDown = (ev) => {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          activateCol(col, true);
        }
      };

      col.addEventListener('mouseenter', onEnter);
      col.addEventListener('focus', onFocus);
      col.addEventListener('click', onClick);
      col.addEventListener('keydown', onKeyDown);

      interactionCleanups.push(() => {
        col.removeEventListener('mouseenter', onEnter);
        col.removeEventListener('focus', onFocus);
        col.removeEventListener('click', onClick);
        col.removeEventListener('keydown', onKeyDown);
        const pillar = col.querySelector('.quantix-bar-pill, .quantix-bar-fill, .quantix-bar') || col;
        gsap.killTweensOf(pillar);
        const tip = col.querySelector('.quantix-bar-tip, .quantix-tooltip');
        if (tip) gsap.killTweensOf(tip);
      });
    }
  }
}

export function initShowcaseMotion() {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return {
      lenis: null,
      gsap,
      ScrollTrigger,
      refresh: () => {},
      dispose: () => {}
    };
  }

  const prefersReducedMotion =
    window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const kpiEls = Array.from(document.querySelectorAll('.kpi-count[data-target]'));
  const barEls = Array.from(document.querySelectorAll('.gsap-bar[data-width]'));

  if (prefersReducedMotion) {
    for (const el of kpiEls) {
      const target = parseFloat(el.getAttribute('data-target') || '0');
      const decimals = parseInt(el.getAttribute('data-decimals') || (String(target).includes('.') ? '2' : '0'), 10);
      const prefix = el.getAttribute('data-prefix') || '';
      const suffix = el.getAttribute('data-suffix') || '';
      el.textContent = formatKpiValue(target, decimals, prefix, suffix);
    }
    for (const bar of barEls) {
      bar.style.width = bar.getAttribute('data-width') || '100%';
    }
    const reducedCleanups = [];
    const reducedBentoHandle = bindBentoStageAnimations();
    reducedCleanups.push(() => reducedBentoHandle.dispose());
    initCard5QuantixBars(reducedCleanups, true);
    return {
      lenis: null,
      gsap,
      ScrollTrigger,
      refresh: () => {},
      dispose: () => {
        for (const cleanup of reducedCleanups) cleanup();
      }
    };
  }

  // 1. Lenis inertial smooth scroll synced to GSAP ticker + ScrollTrigger
  const lenis = new Lenis({
    lerp: 0.085,
    smoothWheel: true
  });

  lenis.on('scroll', ScrollTrigger.update);

  const onTicker = (time) => {
    lenis.raf(time * 1000);
  };
  gsap.ticker.add(onTicker);
  gsap.ticker.lagSmoothing(0);

  // Smooth anchor links
  const anchorCleanups = [];
  const anchors = Array.from(document.querySelectorAll('a[href^="#"]'));
  for (const link of anchors) {
    const handler = (ev) => {
      const href = link.getAttribute('href');
      if (!href || href.length < 2) return;
      const targetEl = document.querySelector(href);
      if (!targetEl) return;
      ev.preventDefault();
      lenis.scrollTo(targetEl, { offset: -72, duration: 1.0 });
    };
    link.addEventListener('click', handler);
    anchorCleanups.push(() => link.removeEventListener('click', handler));
  }

  // 2. Hero staggered entrance (.hero-anim)
  const heroEls = document.querySelectorAll('.hero-anim');
  if (heroEls.length > 0) {
    gsap.fromTo(
      heroEls,
      { opacity: 0, y: 26 },
      {
        opacity: 1,
        y: 0,
        duration: 0.85,
        stagger: 0.1,
        ease: 'power3.out',
        clearProps: 'transform'
      }
    );
  }

  // 3. Animated KPI roll-up counters (.kpi-count[data-target])
  for (const el of kpiEls) {
    const target = parseFloat(el.getAttribute('data-target') || '0');
    const rawAttr = el.getAttribute('data-target') || '0';
    const inferredDecimals = rawAttr.includes('.') ? rawAttr.split('.')[1].length : 0;
    const decimals = el.hasAttribute('data-decimals')
      ? parseInt(el.getAttribute('data-decimals'), 10)
      : inferredDecimals;
    const prefix = el.getAttribute('data-prefix') || '';
    const suffix = el.getAttribute('data-suffix') || '';

    const state = { val: 0 };
    gsap.to(state, {
      val: target,
      duration: 1.45,
      ease: 'power2.out',
      scrollTrigger: {
        trigger: el,
        start: 'top 90%',
        once: true
      },
      onUpdate: () => {
        el.textContent = formatKpiValue(state.val, decimals, prefix, suffix);
      },
      onComplete: () => {
        el.textContent = formatKpiValue(target, decimals, prefix, suffix);
      }
    });
  }

  // 4. Staggered reveal grids (.gsap-reveal & .gsap-stagger > *)
  const revealEls = document.querySelectorAll('.gsap-reveal');
  if (revealEls.length > 0) {
    gsap.set(revealEls, { opacity: 0, y: 24 });
    ScrollTrigger.batch(revealEls, {
      start: 'top 88%',
      once: true,
      onEnter: (batch) => {
        gsap.to(batch, {
          opacity: 1,
          y: 0,
          duration: 0.72,
          stagger: 0.08,
          ease: 'power3.out',
          clearProps: 'transform'
        });
      }
    });
  }

  const staggerChildren = document.querySelectorAll('.gsap-stagger > *');
  if (staggerChildren.length > 0) {
    gsap.set(staggerChildren, { opacity: 0, y: 20 });
    ScrollTrigger.batch(staggerChildren, {
      start: 'top 90%',
      once: true,
      onEnter: (batch) => {
        gsap.to(batch, {
          opacity: 1,
          y: 0,
          duration: 0.65,
          stagger: 0.07,
          ease: 'power2.out',
          clearProps: 'transform'
        });
      }
    });
  }

  // 5. Animated progress bars (.gsap-bar[data-width])
  for (const bar of barEls) {
    const targetW = bar.getAttribute('data-width') || '100%';
    gsap.fromTo(
      bar,
      { width: '0%' },
      {
        width: targetW,
        duration: 1.1,
        ease: 'power2.out',
        scrollTrigger: {
          trigger: bar,
          start: 'top 92%',
          once: true
        }
      }
    );
  }

  // 6. Glowing animated data-pipeline flow pulses
  const activeTweens = [];
  const interactionCleanups = [];

  const pulseEls = document.querySelectorAll('.pipeline-pulse, .gsap-pulse');
  if (pulseEls.length > 0) {
    activeTweens.push(
      gsap.to(pulseEls, {
        opacity: 1,
        scale: 1.06,
        duration: 1.1,
        stagger: { each: 0.22, repeat: -1, yoyo: true },
        ease: 'sine.inOut'
      })
    );
  }

  // 7. Interactive Mouse-Tracking Spotlight & Subtle 3D Tilt (.bento-card, .aurion-card, .chart-card)
  const spotlightCards = Array.from(document.querySelectorAll('.bento-card, .aurion-card, .chart-card'));
  for (const card of spotlightCards) {
    const isBento = card.classList.contains('bento-card');
    const onMove = (ev) => {
      const rect = card.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      card.style.setProperty('--mx', `${x.toFixed(1)}px`);
      card.style.setProperty('--my', `${y.toFixed(1)}px`);

      if (isBento) {
        const nx = (x / rect.width - 0.5) * 2;
        const ny = (y / rect.height - 0.5) * 2;
        gsap.to(card, {
          rotateY: nx * 4.2,
          rotateX: -ny * 4.2,
          transformPerspective: 920,
          duration: 0.36,
          ease: 'power2.out',
          overwrite: 'auto'
        });
      }
    };

    const onLeave = () => {
      if (isBento) {
        gsap.to(card, {
          rotateX: 0,
          rotateY: 0,
          duration: 0.55,
          ease: 'power3.out',
          overwrite: 'auto'
        });
      }
    };

    card.addEventListener('mousemove', onMove);
    card.addEventListener('mouseleave', onLeave);
    interactionCleanups.push(() => {
      card.removeEventListener('mousemove', onMove);
      card.removeEventListener('mouseleave', onLeave);
      if (isBento) gsap.killTweensOf(card);
    });
  }

  // 8. Breathing / Floating Ambient Motion & Scroll Parallax (.hero-orbital-arc, .aurion-horizon-beam, .bento-core-orb)
  const orbitalArcs = document.querySelectorAll('.hero-orbital-arc');
  if (orbitalArcs.length > 0) {
    activeTweens.push(
      gsap.to(orbitalArcs, {
        opacity: 0.92,
        scale: 1.028,
        duration: 3.6,
        repeat: -1,
        yoyo: true,
        ease: 'sine.inOut'
      })
    );
    orbitalArcs.forEach((arc) => {
      activeTweens.push(
        gsap.to(arc, {
          y: -28,
          ease: 'none',
          scrollTrigger: {
            trigger: arc.closest('section, header') || arc,
            start: 'top top',
            end: 'bottom top',
            scrub: true
          }
        })
      );
    });
  }

  const horizonBeams = document.querySelectorAll('.aurion-horizon-beam');
  if (horizonBeams.length > 0) {
    activeTweens.push(
      gsap.to(horizonBeams, {
        opacity: 1,
        scaleX: 1.045,
        duration: 3.2,
        stagger: 0.4,
        repeat: -1,
        yoyo: true,
        ease: 'sine.inOut'
      })
    );
    horizonBeams.forEach((beam) => {
      activeTweens.push(
        gsap.to(beam, {
          y: -20,
          ease: 'none',
          scrollTrigger: {
            trigger: beam.closest('section') || beam,
            start: 'top bottom',
            end: 'bottom top',
            scrub: true
          }
        })
      );
    });
  }

  const coreOrbs = document.querySelectorAll('.bento-core-orb');
  if (coreOrbs.length > 0) {
    activeTweens.push(
      gsap.to(coreOrbs, {
        y: -7,
        scale: 1.07,
        opacity: 1,
        duration: 2.6,
        stagger: 0.35,
        repeat: -1,
        yoyo: true,
        ease: 'sine.inOut'
      })
    );
  }

  // 9. Redesigned 5-Card Bento Micro-Animations + Interactive Stage Sync
  initCard1PcbMotion(activeTweens);
  initCard2TwoGateMotion(activeTweens);
  initCard3SparklineMotion(activeTweens);
  initCard4WaveMotion(activeTweens, interactionCleanups);
  initCard5QuantixBars(interactionCleanups, false);

  const bentoStagesHandle = bindBentoStageAnimations();
  interactionCleanups.push(() => bentoStagesHandle.dispose());

  // 10. Active sticky-nav highlight via ScrollTrigger
  const sections = Array.from(document.querySelectorAll('section[id]'));
  const navLinks = Array.from(document.querySelectorAll('nav a[href^="#"], .sticky-nav a[href^="#"]'));
  if (sections.length > 0 && navLinks.length > 0) {
    const setActiveNav = (id) => {
      for (const a of navLinks) {
        const match = a.getAttribute('href') === `#${id}`;
        a.classList.toggle('is-active', match);
        a.classList.toggle('active', match);
      }
    };

    for (const sec of sections) {
      ScrollTrigger.create({
        trigger: sec,
        start: 'top 42%',
        end: 'bottom 42%',
        onEnter: () => setActiveNav(sec.id),
        onEnterBack: () => setActiveNav(sec.id)
      });
    }
  }

  return {
    lenis,
    gsap,
    ScrollTrigger,
    refresh: () => ScrollTrigger.refresh(),
    dispose: () => {
      gsap.ticker.remove(onTicker);
      lenis.destroy();
      for (const cleanup of anchorCleanups) cleanup();
      for (const cleanup of interactionCleanups) cleanup();
      for (const tw of activeTweens) {
        if (tw && typeof tw.kill === 'function') tw.kill();
      }
      ScrollTrigger.getAll().forEach((st) => st.kill());
    }
  };
}
