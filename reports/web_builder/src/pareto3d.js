import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const PARETO_STYLE_ID = 'vntraffic3d-pareto-styles';

function ensureParetoStyles() {
  if (typeof document === 'undefined') return;
  const existing = document.getElementById(PARETO_STYLE_ID);
  if (existing) existing.remove();
  const style = document.createElement('style');
  style.id = PARETO_STYLE_ID;
  style.textContent = `
    .pareto-labels {
      position: absolute;
      inset: 0;
      pointer-events: none;
      overflow: hidden;
      z-index: 6;
      font-family: "Plus Jakarta Sans", "Bricolage Grotesque", system-ui, sans-serif;
    }
    .pareto-axis-label {
      position: absolute;
      left: 0;
      top: 0;
      transform: translate(-50%, -50%);
      font-family: "Plus Jakarta Sans", system-ui, sans-serif;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.01em;
      color: #E0F2FE;
      background: rgba(9, 16, 34, 0.88);
      border: 1px solid rgba(125, 211, 252, 0.32);
      box-shadow: 0 6px 18px rgba(2, 6, 23, 0.52);
      padding: 4px 10px;
      border-radius: 7px;
      white-space: nowrap;
      backdrop-filter: blur(8px);
    }
    .pareto-model-badge {
      position: absolute;
      left: 0;
      top: 0;
      transform: translate(-50%, -100%);
      pointer-events: auto;
      cursor: pointer;
      padding: 7px 11px;
      border-radius: 10px;
      background: rgba(9, 16, 34, 0.9);
      border: 1px solid rgba(125, 211, 252, 0.35);
      box-shadow: 0 8px 24px rgba(2, 6, 23, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.1);
      color: #FFFFFF;
      font-size: 11.5px;
      line-height: 1.3;
      white-space: nowrap;
      backdrop-filter: blur(10px);
      transition: border-color 150ms ease, box-shadow 150ms ease, background-color 150ms ease;
    }
    .pareto-model-badge:hover {
      border-color: #7DD3FC;
      box-shadow: 0 10px 28px rgba(56, 189, 248, 0.3);
    }
    .pareto-model-badge.is-active {
      border-color: #FFFFFF;
      background: rgba(13, 24, 50, 0.96);
      box-shadow: 0 0 0 1px rgba(125, 211, 252, 0.72), 0 0 26px rgba(129, 140, 248, 0.48), 0 10px 28px rgba(56, 189, 248, 0.32);
    }
    .pareto-badge-head {
      display: flex;
      align-items: center;
      gap: 6px;
      font-weight: 700;
      color: #FFFFFF;
    }
    .pareto-badge-swatch {
      width: 9px;
      height: 9px;
      border-radius: 999px;
      flex: 0 0 auto;
      box-shadow: 0 0 8px currentColor;
    }
    .pareto-badge-meta {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 10px;
      color: #CBD5E1;
      margin-top: 2px;
      font-variant-numeric: tabular-nums;
    }
    .pareto-badge-warn {
      font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 9px;
      font-weight: 700;
      color: #FDE68A;
      background: rgba(245, 158, 11, 0.2);
      border: 1px solid rgba(251, 191, 36, 0.55);
      padding: 0 5px;
      border-radius: 4px;
    }
  `;
  document.head.appendChild(style);
}

const DEFAULT_MODELS = [
  {
    model_key: 'rt_detr_v2',
    display_name: 'RT-DETRv2',
    license: 'Apache-2.0',
    map50: 52.78,
    cpu_openvino_fps: 4.28,
    onnx_size_mb: 76.94,
    gpu_fps: 8.38
  },
  {
    model_key: 'rf_detr',
    display_name: 'RF-DETR',
    license: 'Apache-2.0',
    map50: 48.29,
    cpu_openvino_fps: 2.48,
    onnx_size_mb: 104.17,
    gpu_fps: 12.96
  },
  {
    model_key: 'd_fine',
    display_name: 'D-FINE',
    license: 'Apache-2.0',
    map50: 41.23,
    cpu_openvino_fps: 26.22,
    onnx_size_mb: 14.65,
    gpu_fps: 7.0
  },
  {
    model_key: 'yolo26',
    display_name: 'YOLO26',
    license: 'AGPL-3.0',
    map50: 46.78,
    cpu_openvino_fps: 68.38,
    onnx_size_mb: 9.36,
    gpu_fps: 44.26
  }
];

function resolveColorForModel(key, name) {
  const probe = `${key || ''} ${name || ''}`.toLowerCase();
  if (probe.includes('rt_detr') || probe.includes('rt-detr') || probe.includes('rtdetr')) {
    return { hex: '#38BDF8', num: 0x38bdf8 };
  }
  if (probe.includes('rf_detr') || probe.includes('rf-detr') || probe.includes('rfdetr')) {
    return { hex: '#818CF8', num: 0x818cf8 };
  }
  if (probe.includes('d_fine') || probe.includes('d-fine') || probe.includes('dfine')) {
    return { hex: '#10B981', num: 0x10b981 };
  }
  if (probe.includes('yolo')) {
    return { hex: '#F59E0B', num: 0xf59e0b };
  }
  return { hex: '#38BDF8', num: 0x38bdf8 };
}

function createRadialGlowTexture(hexColor) {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(64, 64, 4, 64, 64, 62);
  grad.addColorStop(0, '#FFFFFF');
  grad.addColorStop(0.24, hexColor);
  grad.addColorStop(0.6, `${hexColor}44`);
  grad.addColorStop(1, 'rgba(6, 13, 30, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function normalizeModels(modelsData) {
  const src = Array.isArray(modelsData) && modelsData.length > 0 ? modelsData : DEFAULT_MODELS;
  return src.map((raw) => {
    const key = raw.model_key || raw.key || raw.id || (raw.display_name || raw.name || 'model').toLowerCase().replace(/[^a-z0-9]+/g, '_');
    const name = raw.display_name || raw.name || raw.label || key;
    const rawMap =
      raw.map50 ??
      raw.map_50 ??
      raw.golden_map50 ??
      raw.map50_pct ??
      (raw.tier_a_detection ? raw.tier_a_detection.map_50 : null) ??
      45;
    const mapPct = rawMap <= 1.0 ? rawMap * 100 : Number(rawMap);

    const fps = Number(
      raw.cpu_openvino_fps ??
        raw.openvino_fps ??
        raw.cpu_fps ??
        raw.fps ??
        (raw.runtime ? raw.runtime.cpu_openvino_fps : null) ??
        10
    );

    const sizeMb = Number(
      raw.onnx_size_mb ??
        raw.size_mb ??
        raw.sizeMb ??
        raw.onnx_mb ??
        (raw.runtime ? raw.runtime.onnx_size_mb : null) ??
        50
    );

    const license = raw.license || (raw.runtime ? raw.runtime.license : 'Apache-2.0');
    const color = resolveColorForModel(key, name);

    return {
      raw,
      key,
      name,
      license,
      mapPct,
      fps,
      sizeMb,
      color
    };
  });
}

// Unified 2D AABB de-overlap pass for BOTH model badges and axis labels
function deOverlapUnified(items, width, height) {
  items.sort((a, b) => {
    if (a.priority !== b.priority) return b.priority - a.priority;
    return a.depth - b.depth;
  });

  const placed = [];
  const pad = 10;
  const gap = 7;

  const collides = (rect) => {
    for (const p of placed) {
      if (
        rect.left < p.right + gap &&
        rect.right > p.left - gap &&
        rect.top < p.bottom + gap &&
        rect.bottom > p.top - gap
      ) {
        return p;
      }
    }
    return null;
  };

  for (const item of items) {
    const halfW = item.w * 0.5;
    const halfH = item.h * 0.5;
    const baseCx = Math.max(pad + halfW, Math.min(width - pad - halfW, item.cx));
    const baseCy = Math.max(pad + halfH, Math.min(height - pad - halfH, item.cy));

    const makeRect = (cx, cy) => ({
      cx,
      cy,
      left: cx - halfW,
      right: cx + halfW,
      top: cy - halfH,
      bottom: cy + halfH
    });

    let best = makeRect(baseCx, baseCy);
    if (collides(best)) {
      const candidates = [];
      const steps = [1, 2, 3, 4, 5, 6];
      const stepY = item.h + gap;
      const stepX = Math.max(item.w * 0.6, 56);

      for (const s of steps) {
        candidates.push([baseCx, baseCy - s * stepY]);
        candidates.push([baseCx, baseCy + s * stepY]);
        candidates.push([baseCx - s * stepX, baseCy]);
        candidates.push([baseCx + s * stepX, baseCy]);
        candidates.push([baseCx - s * stepX * 0.7, baseCy - s * stepY * 0.8]);
        candidates.push([baseCx + s * stepX * 0.7, baseCy - s * stepY * 0.8]);
        candidates.push([baseCx - s * stepX * 0.7, baseCy + s * stepY * 0.8]);
        candidates.push([baseCx + s * stepX * 0.7, baseCy + s * stepY * 0.8]);
      }

      for (const [candX, candY] of candidates) {
        const cx = Math.max(pad + halfW, Math.min(width - pad - halfW, candX));
        const cy = Math.max(pad + halfH, Math.min(height - pad - halfH, candY));
        const rect = makeRect(cx, cy);
        if (!collides(rect)) {
          best = rect;
          break;
        }
      }
    }

    item.finalCx = best.cx;
    item.finalCy = best.cy;
    placed.push(best);
  }
}

export function mountPareto3D(containerEl, modelsData, onSelectModel) {
  if (!containerEl) {
    throw new Error('mountPareto3D requires a valid container element');
  }
  ensureParetoStyles();

  const computedPos = typeof window !== 'undefined' ? window.getComputedStyle(containerEl).position : 'static';
  if (computedPos === 'static') {
    containerEl.style.position = 'relative';
  }
  containerEl.innerHTML = '';

  const width = Math.max(containerEl.clientWidth || 640, 300);
  const height = Math.max(containerEl.clientHeight || 420, 260);

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance'
    });
  } catch (err) {
    const fallback = document.createElement('div');
    fallback.style.cssText = 'padding:24px;color:#F8FAFC;background:#060D1E;border:1px solid rgba(125,211,252,0.35);border-radius:12px;font-size:13px;';
    fallback.textContent = 'Trình duyệt hiện chưa hỗ trợ WebGL2 để hiển thị không gian 3D.';
    containerEl.appendChild(fallback);
    return {
      resetView: () => {},
      focusModel: () => {},
      dispose: () => { containerEl.innerHTML = ''; }
    };
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.18;
  renderer.domElement.style.display = 'block';
  renderer.domElement.style.width = '100%';
  renderer.domElement.style.height = '100%';
  containerEl.appendChild(renderer.domElement);

  const labelLayer = document.createElement('div');
  labelLayer.className = 'pareto-labels';
  containerEl.appendChild(labelLayer);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x060d1e);
  scene.fog = new THREE.Fog(0x060d1e, 34, 78);

  // Cube vertically centered around (0, 0.4, 0): floor at y = -2.8, height = 6.4 -> y in [-2.8 .. +3.6]
  const CUBE_HALF = 4.2;
  const FLOOR_Y = -2.8;
  const CUBE_HEIGHT = 6.4;
  const CUBE_CENTER = new THREE.Vector3(0, 0.4, 0);

  const camera = new THREE.PerspectiveCamera(40, width / height, 0.2, 140);
  const DEFAULT_CAM_POS = new THREE.Vector3(12.2, 6.2, 13.4);
  const DEFAULT_TARGET = CUBE_CENTER.clone();
  camera.position.copy(DEFAULT_CAM_POS);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(DEFAULT_TARGET);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.maxPolarAngle = Math.PI / 2.02;
  controls.minDistance = 12.5;
  controls.maxDistance = 30;
  controls.update();

  // Luminous Aurora-Glass Studio Lighting
  const hemi = new THREE.HemisphereLight(0xbce3ff, 0x1e2952, 1.35);
  hemi.position.set(0, 20, 0);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.85);
  keyLight.position.set(11, 18, 12);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.width = 1024;
  keyLight.shadow.mapSize.height = 1024;
  keyLight.shadow.camera.near = 2;
  keyLight.shadow.camera.far = 42;
  keyLight.shadow.camera.left = -9;
  keyLight.shadow.camera.right = 9;
  keyLight.shadow.camera.top = 10;
  keyLight.shadow.camera.bottom = -8;
  keyLight.shadow.bias = -0.0004;
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0x38bdf8, 1.05);
  rimLight.position.set(-12, 10, -9);
  scene.add(rimLight);

  const indigoRim = new THREE.DirectionalLight(0x818cf8, 0.85);
  indigoRim.position.set(10, 6, -12);
  scene.add(indigoRim);

  const disposableGeos = [];
  const disposableMats = [];
  const disposableTexs = [];

  // Midnight-sapphire glossy studio floor plate
  const floorGeo = new THREE.BoxGeometry(CUBE_HALF * 2 + 0.5, 0.16, CUBE_HALF * 2 + 0.5);
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0x0b1730,
    roughness: 0.36,
    metalness: 0.36
  });
  disposableGeos.push(floorGeo);
  disposableMats.push(floorMat);
  const floorMesh = new THREE.Mesh(floorGeo, floorMat);
  floorMesh.position.set(0, FLOOR_Y - 0.08, 0);
  floorMesh.receiveShadow = true;
  scene.add(floorMesh);

  // Translucent sapphire-indigo frosted glass back & left reference walls
  const wallMat = new THREE.MeshBasicMaterial({
    color: 0x172b52,
    transparent: true,
    opacity: 0.22,
    side: THREE.DoubleSide,
    depthWrite: false
  });
  disposableMats.push(wallMat);

  const backWallGeo = new THREE.PlaneGeometry(CUBE_HALF * 2, CUBE_HEIGHT);
  disposableGeos.push(backWallGeo);
  const backWall = new THREE.Mesh(backWallGeo, wallMat);
  backWall.position.set(0, FLOOR_Y + CUBE_HEIGHT / 2, -CUBE_HALF);
  scene.add(backWall);

  const leftWall = new THREE.Mesh(backWallGeo, wallMat);
  leftWall.rotation.y = Math.PI / 2;
  leftWall.position.set(-CUBE_HALF, FLOOR_Y + CUBE_HEIGHT / 2, 0);
  scene.add(leftWall);

  // Glowing soft sapphire/indigo wireframe cube: rgba(125, 211, 252, 0.22)
  const gridPoints = [];
  const steps = 5;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const x = -CUBE_HALF + t * CUBE_HALF * 2;
    const z = -CUBE_HALF + t * CUBE_HALF * 2;
    const y = FLOOR_Y + t * CUBE_HEIGHT;

    gridPoints.push(new THREE.Vector3(x, FLOOR_Y + 0.012, -CUBE_HALF), new THREE.Vector3(x, FLOOR_Y + 0.012, CUBE_HALF));
    gridPoints.push(new THREE.Vector3(-CUBE_HALF, FLOOR_Y + 0.012, z), new THREE.Vector3(CUBE_HALF, FLOOR_Y + 0.012, z));

    gridPoints.push(new THREE.Vector3(x, FLOOR_Y, -CUBE_HALF), new THREE.Vector3(x, FLOOR_Y + CUBE_HEIGHT, -CUBE_HALF));
    gridPoints.push(new THREE.Vector3(-CUBE_HALF, y, -CUBE_HALF), new THREE.Vector3(CUBE_HALF, y, -CUBE_HALF));

    gridPoints.push(new THREE.Vector3(-CUBE_HALF, FLOOR_Y, z), new THREE.Vector3(-CUBE_HALF, FLOOR_Y + CUBE_HEIGHT, z));
    gridPoints.push(new THREE.Vector3(-CUBE_HALF, y, -CUBE_HALF), new THREE.Vector3(-CUBE_HALF, y, CUBE_HALF));
  }
  const gridGeo = new THREE.BufferGeometry().setFromPoints(gridPoints);
  const gridLineMat = new THREE.LineBasicMaterial({
    color: 0x7dd3fc,
    transparent: true,
    opacity: 0.22
  });
  disposableGeos.push(gridGeo);
  disposableMats.push(gridLineMat);
  scene.add(new THREE.LineSegments(gridGeo, gridLineMat));

  // Luminous Ice-Cyan primary axis edges
  const axisEdgePts = [
    new THREE.Vector3(-CUBE_HALF, FLOOR_Y + 0.02, CUBE_HALF), new THREE.Vector3(CUBE_HALF, FLOOR_Y + 0.02, CUBE_HALF),
    new THREE.Vector3(-CUBE_HALF, FLOOR_Y + 0.02, -CUBE_HALF), new THREE.Vector3(-CUBE_HALF, FLOOR_Y + CUBE_HEIGHT, -CUBE_HALF),
    new THREE.Vector3(CUBE_HALF, FLOOR_Y + 0.02, -CUBE_HALF), new THREE.Vector3(CUBE_HALF, FLOOR_Y + 0.02, CUBE_HALF)
  ];
  const axisEdgeGeo = new THREE.BufferGeometry().setFromPoints(axisEdgePts);
  const axisEdgeMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.88 });
  disposableGeos.push(axisEdgeGeo);
  disposableMats.push(axisEdgeMat);
  scene.add(new THREE.LineSegments(axisEdgeGeo, axisEdgeMat));

  function mapToCube(fps, mapPct, sizeMb) {
    const nx = Math.max(0, Math.min(1, fps / 75));
    const ny = Math.max(0, Math.min(1, (mapPct - 30) / 30));
    // Higher Z = lighter ONNX footprint ("Dung luong nhe hon")
    const nz = 1 - Math.max(0, Math.min(1, sizeMb / 115));
    return new THREE.Vector3(
      -CUBE_HALF + nx * CUBE_HALF * 2,
      FLOOR_Y + ny * CUBE_HEIGHT,
      -CUBE_HALF + nz * CUBE_HALF * 2
    );
  }

  const normalized = normalizeModels(modelsData);
  const interactiveMeshes = [];
  const modelEntries = [];
  let selectedKey = normalized[0] ? normalized[0].key : null;
  let hoveredKey = null;

  const sphereGeo = new THREE.SphereGeometry(0.46, 32, 24);
  const haloInnerGeo = new THREE.TorusGeometry(0.68, 0.048, 12, 42);
  const haloOuterGeo = new THREE.TorusGeometry(0.94, 0.03, 10, 48);
  const ringGeo = new THREE.RingGeometry(0.24, 0.44, 28);
  ringGeo.rotateX(-Math.PI / 2);
  disposableGeos.push(sphereGeo, haloInnerGeo, haloOuterGeo, ringGeo);

  for (const m of normalized) {
    const pos = mapToCube(m.fps, m.mapPct, m.sizeMb);

    const sphereMat = new THREE.MeshPhysicalMaterial({
      color: m.color.num,
      roughness: 0.14,
      metalness: 0.42,
      clearcoat: 1.0,
      clearcoatRoughness: 0.08,
      emissive: m.color.num,
      emissiveIntensity: 0.36
    });
    disposableMats.push(sphereMat);

    const sphere = new THREE.Mesh(sphereGeo, sphereMat);
    sphere.position.copy(pos);
    sphere.castShadow = true;
    sphere.userData = { modelKey: m.key };
    scene.add(sphere);
    interactiveMeshes.push(sphere);

    // Subtle radial emissive halo sprite
    const glowTex = createRadialGlowTexture(m.color.hex);
    disposableTexs.push(glowTex);
    const glowSpriteMat = new THREE.SpriteMaterial({
      map: glowTex,
      transparent: true,
      opacity: 0.55,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    disposableMats.push(glowSpriteMat);
    const glowSprite = new THREE.Sprite(glowSpriteMat);
    glowSprite.position.copy(pos);
    glowSprite.scale.set(2.1, 2.1, 1);
    scene.add(glowSprite);

    // Luminous orbital selection halos
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.0
    });
    const outerHaloMat = new THREE.MeshBasicMaterial({
      color: 0x818cf8,
      transparent: true,
      opacity: 0.0
    });
    disposableMats.push(haloMat, outerHaloMat);

    const halo = new THREE.Mesh(haloInnerGeo, haloMat);
    halo.position.copy(pos);
    scene.add(halo);

    const outerHalo = new THREE.Mesh(haloOuterGeo, outerHaloMat);
    outerHalo.position.copy(pos);
    scene.add(outerHalo);

    // Vertical dashed stem to floor projection ring
    const stemGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(pos.x, FLOOR_Y + 0.03, pos.z),
      new THREE.Vector3(pos.x, pos.y - 0.46, pos.z)
    ]);
    const stemMat = new THREE.LineDashedMaterial({
      color: m.color.num,
      dashSize: 0.22,
      gapSize: 0.14,
      transparent: true,
      opacity: 0.85
    });
    disposableGeos.push(stemGeo);
    disposableMats.push(stemMat);
    const stem = new THREE.Line(stemGeo, stemMat);
    stem.computeLineDistances();
    scene.add(stem);

    const ringMat = new THREE.MeshBasicMaterial({
      color: m.color.num,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    disposableMats.push(ringMat);
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.position.set(pos.x, FLOOR_Y + 0.028, pos.z);
    scene.add(ring);

    const badge = document.createElement('div');
    badge.className = 'pareto-model-badge';
    const isAgpl = String(m.license || '').toUpperCase().includes('AGPL');
    const warnHtml = isAgpl ? '<span class="pareto-badge-warn">AGPL-3.0</span>' : '';
    badge.innerHTML = `
      <div class="pareto-badge-head">
        <span class="pareto-badge-swatch" style="background:${m.color.hex};color:${m.color.hex}"></span>
        <span>${m.name}</span>
        ${warnHtml}
      </div>
      <div class="pareto-badge-meta">${m.mapPct.toFixed(1)}% mAP | ${m.fps.toFixed(1)} FPS | ${m.sizeMb.toFixed(1)} MB</div>
    `;
    badge.addEventListener('click', () => focusAndSelect(m.key));
    labelLayer.appendChild(badge);

    modelEntries.push({
      model: m,
      pos,
      sphere,
      sphereMat,
      glowSprite,
      glowSpriteMat,
      halo,
      haloMat,
      outerHalo,
      outerHaloMat,
      badge
    });
  }

  // Crisp Vietnamese Axis HTML labels
  const axisSpecs = [
    { text: 'Tốc độ CPU (FPS)', pos: new THREE.Vector3(0, FLOOR_Y - 0.45, CUBE_HALF + 0.95) },
    { text: 'Độ chính xác mAP@50 (%)', pos: new THREE.Vector3(-CUBE_HALF - 0.35, FLOOR_Y + CUBE_HEIGHT + 0.65, -CUBE_HALF) },
    { text: 'Dung lượng nhẹ hơn (MB)', pos: new THREE.Vector3(CUBE_HALF + 1.05, FLOOR_Y - 0.45, 0) }
  ];
  const axisOverlays = axisSpecs.map((spec) => {
    const el = document.createElement('div');
    el.className = 'pareto-axis-label';
    el.textContent = spec.text;
    labelLayer.appendChild(el);
    return { el, pos: spec.pos };
  });

  let camTransition = null;
  const stopTransition = () => { camTransition = null; };
  controls.addEventListener('start', stopTransition);

  function computeWideOrbitForEntry(entry) {
    const biasedTarget = CUBE_CENTER.clone().lerp(entry.pos, 0.18);
    const baseDir = new THREE.Vector3(
      11.6 + entry.pos.x * 0.45,
      6.4 + Math.max(0, entry.pos.y * 0.25),
      12.8 + entry.pos.z * 0.45
    );
    const orbitDist = 17.5;
    baseDir.normalize().multiplyScalar(orbitDist);
    return {
      pos: biasedTarget.clone().add(baseDir),
      target: biasedTarget
    };
  }

  function focusAndSelect(modelKey) {
    const entry = modelEntries.find((e) => e.model.key === modelKey || e.model.name === modelKey);
    if (!entry) return;
    selectedKey = entry.model.key;
    camTransition = computeWideOrbitForEntry(entry);
    if (typeof onSelectModel === 'function') {
      onSelectModel(entry.model.raw);
    }
  }

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let pointerDownPos = null;

  function updatePointer(ev) {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  }

  function onPointerMove(ev) {
    updatePointer(ev);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(interactiveMeshes, false);
    if (hits.length > 0) {
      hoveredKey = hits[0].object.userData.modelKey;
      renderer.domElement.style.cursor = 'pointer';
    } else {
      hoveredKey = null;
      renderer.domElement.style.cursor = 'grab';
    }
  }

  function onPointerDown(ev) {
    pointerDownPos = { x: ev.clientX, y: ev.clientY };
  }

  function onPointerUp(ev) {
    if (!pointerDownPos) return;
    const dx = ev.clientX - pointerDownPos.x;
    const dy = ev.clientY - pointerDownPos.y;
    pointerDownPos = null;
    if (Math.hypot(dx, dy) > 6) return;
    updatePointer(ev);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(interactiveMeshes, false);
    if (hits.length > 0) {
      focusAndSelect(hits[0].object.userData.modelKey);
    }
  }

  renderer.domElement.addEventListener('pointermove', onPointerMove);
  renderer.domElement.addEventListener('pointerdown', onPointerDown);
  renderer.domElement.addEventListener('pointerup', onPointerUp);

  const projVec = new THREE.Vector3();
  let disposed = false;
  let rafId = 0;
  let lastTime = performance.now();
  let elapsed = 0;

  function updateOverlays(vw, vh) {
    const unifiedItems = [];

    for (const entry of modelEntries) {
      const topPos = entry.pos.clone();
      topPos.y += 0.72;
      projVec.copy(topPos).project(camera);
      if (projVec.z < -1 || projVec.z > 1) {
        entry.badge.style.display = 'none';
        continue;
      }
      entry.badge.style.display = 'block';
      const isFocused = entry.model.key === selectedKey || entry.model.key === hoveredKey;
      entry.badge.classList.toggle('is-active', isFocused);

      const sx = (projVec.x * 0.5 + 0.5) * vw;
      const sy = (-projVec.y * 0.5 + 0.5) * vh;
      const bw = entry.badge.offsetWidth || 156;
      const bh = entry.badge.offsetHeight || 40;
      unifiedItems.push({
        el: entry.badge,
        cx: sx,
        cy: sy - bh * 0.5,
        w: bw,
        h: bh,
        depth: projVec.z,
        priority: isFocused ? 12 : 10
      });
    }

    for (const ax of axisOverlays) {
      projVec.copy(ax.pos).project(camera);
      if (projVec.z < -1 || projVec.z > 1) {
        ax.el.style.display = 'none';
        continue;
      }
      ax.el.style.display = 'block';
      const sx = (projVec.x * 0.5 + 0.5) * vw;
      const sy = (-projVec.y * 0.5 + 0.5) * vh;
      const aw = ax.el.offsetWidth || 148;
      const ah = ax.el.offsetHeight || 24;
      unifiedItems.push({
        el: ax.el,
        cx: sx,
        cy: sy,
        w: aw,
        h: ah,
        depth: projVec.z,
        priority: 5
      });
    }

    deOverlapUnified(unifiedItems, vw, vh);

    for (const item of unifiedItems) {
      item.el.style.transform = `translate(${item.finalCx.toFixed(1)}px, ${item.finalCy.toFixed(1)}px) translate(-50%, -50%)`;
    }
  }

  function animate(now) {
    if (disposed) return;
    rafId = requestAnimationFrame(animate);
    const dt = Math.min(Math.max((now - lastTime) / 1000, 0.001), 0.05);
    lastTime = now;
    elapsed += dt;

    if (camTransition) {
      const k = 1 - Math.exp(-7.5 * dt);
      camera.position.lerp(camTransition.pos, k);
      controls.target.lerp(camTransition.target, k);
      if (
        camera.position.distanceTo(camTransition.pos) < 0.05 &&
        controls.target.distanceTo(camTransition.target) < 0.05
      ) {
        camera.position.copy(camTransition.pos);
        controls.target.copy(camTransition.target);
        camTransition = null;
      }
    }

    const pulse = 1 + Math.sin(elapsed * 4.2) * 0.1;

    for (const entry of modelEntries) {
      const isSelected = entry.model.key === selectedKey;
      const isHovered = entry.model.key === hoveredKey;
      const active = isSelected || isHovered;
      const targetScale = isSelected ? 1.24 : isHovered ? 1.14 : 1.0;
      const s = THREE.MathUtils.lerp(entry.sphere.scale.x, targetScale, 1 - Math.exp(-10 * dt));
      entry.sphere.scale.setScalar(s);
      entry.sphereMat.emissiveIntensity = active ? 0.72 : 0.36;

      const glowSize = isSelected ? 2.85 * pulse : isHovered ? 2.45 : 2.05;
      entry.glowSprite.scale.set(glowSize, glowSize, 1);
      entry.glowSpriteMat.opacity = isSelected ? 0.85 : isHovered ? 0.68 : 0.48;

      entry.halo.lookAt(camera.position);
      entry.halo.scale.setScalar(isSelected ? pulse : 1.0);
      entry.haloMat.opacity = THREE.MathUtils.lerp(
        entry.haloMat.opacity,
        isSelected ? 0.92 : isHovered ? 0.58 : 0.0,
        1 - Math.exp(-10 * dt)
      );

      entry.outerHalo.rotation.x = elapsed * 1.4;
      entry.outerHalo.rotation.y = elapsed * 1.1;
      entry.outerHalo.scale.setScalar(isSelected ? 0.96 + Math.sin(elapsed * 3.0) * 0.08 : 0.85);
      entry.outerHaloMat.opacity = THREE.MathUtils.lerp(
        entry.outerHaloMat.opacity,
        isSelected ? 0.58 : 0.0,
        1 - Math.exp(-10 * dt)
      );
    }

    controls.update();
    renderer.render(scene, camera);
    updateOverlays(containerEl.clientWidth || width, containerEl.clientHeight || height);
  }

  let resizeObserver = null;
  function handleResize() {
    if (disposed) return;
    const nw = Math.max(containerEl.clientWidth || 300, 200);
    const nh = Math.max(containerEl.clientHeight || 240, 200);
    camera.aspect = nw / nh;
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh);
  }
  if (typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(containerEl);
  } else {
    window.addEventListener('resize', handleResize);
  }

  rafId = requestAnimationFrame(animate);

  return {
    resetView() {
      camTransition = {
        pos: DEFAULT_CAM_POS.clone(),
        target: DEFAULT_TARGET.clone()
      };
    },
    focusModel(modelKey) {
      focusAndSelect(modelKey);
    },
    dispose() {
      disposed = true;
      cancelAnimationFrame(rafId);
      if (resizeObserver) resizeObserver.disconnect();
      else window.removeEventListener('resize', handleResize);
      controls.removeEventListener('start', stopTransition);
      controls.dispose();
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);

      for (const g of disposableGeos) g.dispose();
      for (const m of disposableMats) m.dispose();
      for (const t of disposableTexs) t.dispose();
      renderer.dispose();
      containerEl.innerHTML = '';
    }
  };
}
