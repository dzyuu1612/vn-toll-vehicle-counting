import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { createVehicleInstance, CLASS_PALETTE } from './vehicles.js';

const STYLE_TAG_ID = 'vntraffic3d-overlay-styles';

export const TWIN_CAMERA_LABELS = {
  iso: 'Góc nhìn 3D',
  gantry: 'Camera Cổng ETC',
  side: 'Mặt cắt ngang',
  top: 'Nhìn từ trên xuống',
  boxesOn: 'Khung nhận diện: BẬT',
  boxesOff: 'Khung nhận diện: TẮT',
  pause: 'Tạm dừng',
  resume: 'Chạy tiếp'
};

function ensureStyles() {
  if (typeof document === 'undefined') return;
  const existing = document.getElementById(STYLE_TAG_ID);
  if (existing) existing.remove();
  const style = document.createElement('style');
  style.id = STYLE_TAG_ID;
  style.textContent = `
    .twin-labels {
      position: absolute;
      inset: 0;
      pointer-events: none;
      overflow: hidden;
      z-index: 6;
      font-family: "Plus Jakarta Sans", "Bricolage Grotesque", system-ui, sans-serif;
    }
    .twin-badge {
      position: absolute;
      left: 0;
      top: 0;
      transform: translate(-50%, -100%);
      padding: 4px 10px;
      border-radius: 8px;
      font-size: 11px;
      font-weight: 700;
      line-height: 1.25;
      letter-spacing: 0.01em;
      white-space: nowrap;
      color: #FFFFFF;
      background: rgba(10, 18, 36, 0.84);
      border: 1px solid rgba(125, 211, 252, 0.35);
      box-shadow: 0 8px 24px rgba(2, 6, 23, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.12);
      backdrop-filter: blur(8px);
      will-change: transform;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .twin-badge-dot {
      width: 7px;
      height: 7px;
      border-radius: 999px;
      flex: 0 0 auto;
      box-shadow: 0 0 8px currentColor;
    }
    .twin-badge-gate {
      font-family: "Plus Jakarta Sans", system-ui, sans-serif;
      font-size: 10.5px;
      font-weight: 800;
      letter-spacing: 0.05em;
      padding: 5px 12px;
      border-radius: 999px;
      backdrop-filter: blur(8px);
    }
    .twin-badge-entry {
      background: rgba(6, 46, 36, 0.86);
      color: #A7F3D0;
      border: 1.5px solid #10B981;
      box-shadow: 0 0 18px rgba(16, 185, 129, 0.36);
    }
    .twin-badge-exit {
      background: rgba(58, 34, 6, 0.86);
      color: #FDE68A;
      border: 1.5px solid #F59E0B;
      box-shadow: 0 0 18px rgba(245, 158, 11, 0.36);
    }
    .twin-badge-flash-entry {
      border-color: #34D399;
      background: rgba(6, 78, 59, 0.94);
      color: #FFFFFF;
      box-shadow: 0 0 20px rgba(16, 185, 129, 0.62);
    }
    .twin-badge-flash-exit {
      border-color: #FBBF24;
      background: rgba(120, 53, 15, 0.94);
      color: #FFFFFF;
      box-shadow: 0 0 20px rgba(245, 158, 11, 0.62);
    }
    .twin-badge-merged {
      background: rgba(56, 189, 248, 0.22);
      color: #7DD3FC;
      border: 1px solid rgba(125, 211, 252, 0.5);
      font-family: "Plus Jakarta Sans", system-ui, sans-serif;
      font-size: 9px;
      font-weight: 700;
      padding: 1px 5px;
      border-radius: 4px;
      letter-spacing: 0.03em;
    }
    .twin-inline-bar {
      position: absolute;
      left: 12px;
      bottom: 12px;
      z-index: 8;
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      padding: 6px 8px;
      border-radius: 999px;
      background: rgba(10, 18, 36, 0.84);
      border: 1px solid rgba(125, 211, 252, 0.3);
      box-shadow: 0 10px 28px rgba(2, 6, 23, 0.6);
      backdrop-filter: blur(10px);
    }
    .twin-inline-btn {
      appearance: none;
      border: 1px solid rgba(148, 163, 184, 0.26);
      background: rgba(15, 23, 42, 0.72);
      color: #E2E8F0;
      font-family: "Plus Jakarta Sans", system-ui, sans-serif;
      font-size: 11.5px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 150ms ease;
    }
    .twin-inline-btn:hover {
      border-color: rgba(125, 211, 252, 0.65);
      color: #FFFFFF;
      background: rgba(30, 41, 59, 0.88);
    }
    .twin-inline-btn.is-active {
      background: #FFFFFF;
      border-color: #FFFFFF;
      color: #050814;
      box-shadow: 0 0 18px rgba(125, 211, 252, 0.45);
    }
  `;
  document.head.appendChild(style);
}

function createLuminousAsphaltTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#1C2A44';
  ctx.fillRect(0, 0, 512, 512);

  let seed = 1337;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
  for (let i = 0; i < 16000; i++) {
    const x = Math.floor(rand() * 512);
    const y = Math.floor(rand() * 512);
    if (rand() > 0.5) {
      ctx.fillStyle = 'rgba(186, 230, 253, 0.06)';
    } else {
      ctx.fillStyle = 'rgba(6, 12, 28, 0.18)';
    }
    ctx.fillRect(x, y, 2, 2);
  }
  // Subtle illuminated tire sheen strips
  ctx.fillStyle = 'rgba(125, 211, 252, 0.055)';
  for (const xBand of [56, 184, 328, 456]) {
    ctx.fillRect(xBand - 18, 0, 36, 512);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 7);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createHorizonSkyTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createLinearGradient(0, 0, 0, 256);
  grad.addColorStop(0.0, '#050A18');
  grad.addColorStop(0.32, '#070E20');
  grad.addColorStop(0.47, '#153C72');
  grad.addColorStop(0.52, '#2B6CB0');
  grad.addColorStop(0.56, '#153C72');
  grad.addColorStop(0.72, '#081228');
  grad.addColorStop(1.0, '#050A18');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 256);

  // Radiant Aurion ice-blue optical horizon bloom across center band
  const glow = ctx.createRadialGradient(256, 130, 12, 256, 130, 220);
  glow.addColorStop(0, 'rgba(186, 230, 253, 0.42)');
  glow.addColorStop(0.45, 'rgba(56, 189, 248, 0.22)');
  glow.addColorStop(0.75, 'rgba(129, 140, 248, 0.12)');
  glow.addColorStop(1, 'rgba(7, 14, 32, 0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, 512, 256);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createScanCurtainTexture(hexColor) {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, 256, 128);

  const grad = ctx.createLinearGradient(0, 128, 0, 0);
  grad.addColorStop(0, hexColor);
  grad.addColorStop(0.65, hexColor);
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 128);

  ctx.fillStyle = 'rgba(255,255,255,0.42)';
  for (let y = 6; y < 124; y += 10) {
    ctx.fillRect(0, y, 256, 2);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createBarrierTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 32;
  const ctx = canvas.getContext('2d');
  for (let i = 0; i < 8; i++) {
    ctx.fillStyle = i % 2 === 0 ? '#EF4444' : '#FFFFFF';
    ctx.fillRect(i * 32, 0, 32, 32);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function createGantrySignTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');

  // Luminous sapphire-aurora icy-blue LED signboard
  const grad = ctx.createLinearGradient(0, 0, 1024, 0);
  grad.addColorStop(0, '#07142C');
  grad.addColorStop(0.25, '#0F3064');
  grad.addColorStop(0.5, '#1D4ED8');
  grad.addColorStop(0.75, '#0F3064');
  grad.addColorStop(1, '#07142C');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 1024, 128);

  ctx.strokeStyle = '#7DD3FC';
  ctx.lineWidth = 6;
  ctx.strokeRect(6, 6, 1012, 116);

  ctx.save();
  ctx.shadowColor = 'rgba(125, 211, 252, 0.85)';
  ctx.shadowBlur = 14;
  ctx.fillStyle = '#FFFFFF';
  ctx.font = '800 38px "Plus Jakarta Sans", "Bricolage Grotesque", system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('TRẠM THU PHÍ ETC VN-6 · 2 CỔNG ẢO AI', 512, 66);
  ctx.restore();

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildRoadAndPlaza(scene) {
  const disposable = { geos: [], mats: [], texs: [] };
  const track = (geo, mat) => {
    if (geo) disposable.geos.push(geo);
    if (mat) disposable.mats.push(mat);
  };

  // Luminous Sapphire-Aurora atmospheric horizon sky dome
  const skyTex = createHorizonSkyTexture();
  disposable.texs.push(skyTex);
  const skyGeo = new THREE.SphereGeometry(145, 32, 20);
  const skyMat = new THREE.MeshBasicMaterial({
    map: skyTex,
    side: THREE.BackSide,
    depthWrite: false,
    fog: false
  });
  track(skyGeo, skyMat);
  const skyDome = new THREE.Mesh(skyGeo, skyMat);
  skyDome.position.set(0, 2, 0);
  scene.add(skyDome);

  // Midnight-sapphire showroom plaza deck
  const studioGeo = new THREE.PlaneGeometry(260, 260);
  studioGeo.rotateX(-Math.PI / 2);
  const studioMat = new THREE.MeshStandardMaterial({
    color: 0x0a142b,
    roughness: 0.62,
    metalness: 0.24
  });
  track(studioGeo, studioMat);
  const studioFloor = new THREE.Mesh(studioGeo, studioMat);
  studioFloor.position.y = 0;
  studioFloor.receiveShadow = true;
  scene.add(studioFloor);

  // Subtle sapphire architectural showroom grid
  const grid = new THREE.GridHelper(180, 45, 0x25508f, 0x162b52);
  grid.position.y = 0.008;
  grid.material.opacity = 0.45;
  grid.material.transparent = true;
  scene.add(grid);

  // Illuminated midnight-slate 4-lane asphalt highway (#1C2A44)
  const asphaltTex = createLuminousAsphaltTexture();
  disposable.texs.push(asphaltTex);
  const roadGeo = new THREE.BoxGeometry(18, 0.08, 64);
  const roadMat = new THREE.MeshStandardMaterial({
    map: asphaltTex,
    roughness: 0.56,
    metalness: 0.16
  });
  track(roadGeo, roadMat);
  const road = new THREE.Mesh(roadGeo, roadMat);
  road.position.set(0, 0.02, 0);
  road.receiveShadow = true;
  scene.add(road);

  // Brushed metallic sapphire-slate side curbs + luminous ice-blue trim
  const curbGeo = new THREE.BoxGeometry(0.65, 0.24, 64);
  const curbMat = new THREE.MeshStandardMaterial({
    color: 0x475569,
    roughness: 0.36,
    metalness: 0.52
  });
  const curbGlowGeo = new THREE.BoxGeometry(0.08, 0.05, 64);
  const curbGlowMat = new THREE.MeshBasicMaterial({
    color: 0x7dd3fc,
    transparent: true,
    opacity: 0.72
  });
  track(curbGeo, curbMat);
  track(curbGlowGeo, curbGlowMat);
  for (const sx of [-9.32, 9.32]) {
    const curb = new THREE.Mesh(curbGeo, curbMat);
    curb.position.set(sx, 0.12, 0);
    curb.castShadow = true;
    curb.receiveShadow = true;
    scene.add(curb);

    const glowStrip = new THREE.Mesh(curbGlowGeo, curbGlowMat);
    glowStrip.position.set(sx > 0 ? 8.98 : -8.98, 0.24, 0);
    scene.add(glowStrip);
  }

  // Crisp glowing white lane lines & amber highway median/shoulder lines
  const yellowMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24 });
  const whiteMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  disposable.mats.push(yellowMat, whiteMat);

  const shoulderGeo = new THREE.PlaneGeometry(0.16, 62);
  shoulderGeo.rotateX(-Math.PI / 2);
  disposable.geos.push(shoulderGeo);
  for (const sx of [-8.45, 8.45, -0.14, 0.14]) {
    const line = new THREE.Mesh(shoulderGeo, yellowMat);
    line.position.set(sx, 0.068, 0);
    scene.add(line);
  }

  // Crisp glowing white dashed lane markers at x = -4.5 and x = +4.5
  const dashGeo = new THREE.PlaneGeometry(0.18, 2.4);
  dashGeo.rotateX(-Math.PI / 2);
  disposable.geos.push(dashGeo);
  for (const lx of [-4.5, 4.5]) {
    for (let z = -29; z <= 29; z += 4.6) {
      const dash = new THREE.Mesh(dashGeo, whiteMat);
      dash.position.set(lx, 0.068, z);
      scene.add(dash);
    }
  }

  // Luminous sky-cyan buffer zone between Entry (z=-4.5) and Exit (z=+4.5)
  const bufferGeo = new THREE.PlaneGeometry(17.2, 9.0);
  bufferGeo.rotateX(-Math.PI / 2);
  const bufferMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.16,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });
  track(bufferGeo, bufferMat);
  const bufferPlane = new THREE.Mesh(bufferGeo, bufferMat);
  bufferPlane.position.set(0, 0.064, 0);
  scene.add(bufferPlane);

  const cyanDashGeo = new THREE.PlaneGeometry(0.18, 0.9);
  cyanDashGeo.rotateX(-Math.PI / 2);
  const cyanLineMat = new THREE.MeshBasicMaterial({
    color: 0x7dd3fc,
    transparent: true,
    opacity: 0.92
  });
  track(cyanDashGeo, cyanLineMat);
  for (const bx of [-8.75, 8.75]) {
    for (let z = -3.8; z <= 3.8; z += 1.52) {
      const td = new THREE.Mesh(cyanDashGeo, cyanLineMat);
      td.position.set(bx, 0.07, z);
      scene.add(td);
    }
  }

  // Crisp glowing white directional chevrons on asphalt
  const arrowShape = new THREE.Shape();
  arrowShape.moveTo(0, 0.85);
  arrowShape.lineTo(0.58, -0.35);
  arrowShape.lineTo(0.24, -0.35);
  arrowShape.lineTo(0.24, -0.85);
  arrowShape.lineTo(-0.24, -0.85);
  arrowShape.lineTo(-0.24, -0.35);
  arrowShape.lineTo(-0.58, -0.35);
  arrowShape.closePath();
  const arrowGeo = new THREE.ShapeGeometry(arrowShape);
  arrowGeo.rotateX(-Math.PI / 2);
  const arrowMat = new THREE.MeshBasicMaterial({
    color: 0xe0f2fe,
    transparent: true,
    opacity: 0.65
  });
  track(arrowGeo, arrowMat);

  const arrowPlacements = [
    { x: -6.5, z: -12.5, rot: Math.PI },
    { x: -2.3, z: -12.5, rot: Math.PI },
    { x: -6.5, z: 11.5, rot: Math.PI },
    { x: -2.3, z: 11.5, rot: Math.PI },
    { x: 2.3, z: -12.5, rot: 0 },
    { x: 6.5, z: -12.5, rot: 0 },
    { x: 2.3, z: 11.5, rot: 0 },
    { x: 6.5, z: 11.5, rot: 0 }
  ];
  for (const ap of arrowPlacements) {
    const m = new THREE.Mesh(arrowGeo, arrowMat);
    m.position.set(ap.x, 0.07, ap.z);
    m.rotation.y = ap.rot;
    scene.add(m);
  }

  // Brushed Metallic Silver-White ETC Steel Truss Gantry at z = -7.5
  const gantryGroup = new THREE.Group();
  gantryGroup.position.set(0, 0, -7.5);
  const whiteSteelMat = new THREE.MeshStandardMaterial({
    color: 0xe8f0fa,
    roughness: 0.22,
    metalness: 0.62
  });
  const silverSteelMat = new THREE.MeshStandardMaterial({
    color: 0x94a3b8,
    roughness: 0.26,
    metalness: 0.72
  });
  const concreteMat = new THREE.MeshStandardMaterial({
    color: 0x334155,
    roughness: 0.54,
    metalness: 0.25
  });
  const ledBlueBannerMat = new THREE.MeshStandardMaterial({
    color: 0x7dd3fc,
    emissive: 0x38bdf8,
    emissiveIntensity: 2.2,
    roughness: 0.1
  });
  const ledGreenMat = new THREE.MeshStandardMaterial({
    color: 0x34d399,
    emissive: 0x10b981,
    emissiveIntensity: 2.4,
    roughness: 0.12
  });
  disposable.mats.push(whiteSteelMat, silverSteelMat, concreteMat, ledBlueBannerMat, ledGreenMat);

  const pierHeight = 7.4;
  const pierGeo = new THREE.CylinderGeometry(0.18, 0.22, pierHeight, 12);
  const basePedGeo = new THREE.BoxGeometry(1.15, 0.75, 1.85);
  const strutGeo = new THREE.CylinderGeometry(0.065, 0.065, 1.35, 8);
  disposable.geos.push(pierGeo, basePedGeo, strutGeo);

  for (const px of [-10.5, 10.5]) {
    const ped = new THREE.Mesh(basePedGeo, concreteMat);
    ped.position.set(px, 0.375, 0);
    ped.castShadow = true;
    ped.receiveShadow = true;
    gantryGroup.add(ped);

    for (const pz of [-0.45, 0.45]) {
      const col = new THREE.Mesh(pierGeo, whiteSteelMat);
      col.position.set(px, pierHeight / 2 + 0.35, pz);
      col.castShadow = true;
      gantryGroup.add(col);
    }

    for (let y = 1.4; y <= 6.6; y += 1.3) {
      const brace = new THREE.Mesh(strutGeo, silverSteelMat);
      brace.position.set(px, y, 0);
      brace.rotation.x = Math.PI / 4;
      gantryGroup.add(brace);
    }
  }

  const spanLen = 21.8;
  const chordGeo = new THREE.CylinderGeometry(0.11, 0.11, spanLen, 10);
  chordGeo.rotateZ(Math.PI / 2);
  disposable.geos.push(chordGeo);

  const chordOffsets = [
    [6.6, -0.42],
    [6.6, 0.42],
    [7.45, -0.42],
    [7.45, 0.42]
  ];
  for (const [cy, cz] of chordOffsets) {
    const chord = new THREE.Mesh(chordGeo, whiteSteelMat);
    chord.position.set(0, cy, cz);
    chord.castShadow = true;
    gantryGroup.add(chord);
  }

  const webGeo = new THREE.CylinderGeometry(0.055, 0.055, 1.24, 8);
  disposable.geos.push(webGeo);
  for (let x = -9.6; x <= 9.6; x += 1.6) {
    for (const wz of [-0.42, 0.42]) {
      const diag = new THREE.Mesh(webGeo, silverSteelMat);
      diag.position.set(x, 7.02, wz);
      diag.rotation.z = (Math.round(x) % 2 === 0 ? 1 : -1) * 0.62;
      gantryGroup.add(diag);
    }
  }

  // Modern Overhead ETC Signboard with blue/cyan LED trim
  const signTex = createGantrySignTexture();
  disposable.texs.push(signTex);
  const signGeo = new THREE.BoxGeometry(11.8, 1.08, 0.18);
  const signFrontMat = new THREE.MeshStandardMaterial({
    map: signTex,
    emissive: 0xffffff,
    emissiveMap: signTex,
    emissiveIntensity: 0.95,
    roughness: 0.16,
    metalness: 0.12
  });
  track(signGeo, signFrontMat);
  const signBoard = new THREE.Mesh(signGeo, [
    silverSteelMat,
    silverSteelMat,
    silverSteelMat,
    silverSteelMat,
    signFrontMat,
    signFrontMat
  ]);
  signBoard.position.set(0, 7.06, 0.56);
  signBoard.castShadow = true;
  gantryGroup.add(signBoard);

  // Glowing blue/cyan LED lane accent strip along lower gantry beam
  const bannerStripGeo = new THREE.BoxGeometry(18.6, 0.12, 0.12);
  disposable.geos.push(bannerStripGeo);
  const bannerStrip = new THREE.Mesh(bannerStripGeo, ledBlueBannerMat);
  bannerStrip.position.set(0, 6.48, 0.48);
  gantryGroup.add(bannerStrip);

  // 4 Lane LED banners + emerald chevrons + white/silver CCTV cameras + soft cyan FOV sight-cones
  const fovGroup = new THREE.Group();
  const fovConeGeo = new THREE.ConeGeometry(2.85, 10.6, 4, 1, true);
  fovConeGeo.rotateY(Math.PI / 4);
  const fovConeMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.13,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    depthWrite: false
  });
  track(fovConeGeo, fovConeMat);

  const camBodyGeo = new THREE.BoxGeometry(0.42, 0.32, 0.72);
  const camHoodGeo = new THREE.BoxGeometry(0.48, 0.06, 0.84);
  const camLensGeo = new THREE.CylinderGeometry(0.11, 0.12, 0.18, 12);
  camLensGeo.rotateX(Math.PI / 2);
  const camMountGeo = new THREE.CylinderGeometry(0.05, 0.05, 0.65, 8);
  const ledPanelGeo = new THREE.BoxGeometry(0.82, 0.6, 0.12);
  const ledBarGeo = new THREE.BoxGeometry(0.32, 0.09, 0.05);
  const darkLensMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.3, metalness: 0.6 });
  disposable.mats.push(darkLensMat);
  disposable.geos.push(camBodyGeo, camHoodGeo, camLensGeo, camMountGeo, ledPanelGeo, ledBarGeo);

  const laneCenters = [-6.5, -2.3, 2.3, 6.5];
  for (const lx of laneCenters) {
    const ledHousing = new THREE.Mesh(ledPanelGeo, darkLensMat);
    ledHousing.position.set(lx, 6.08, 0.52);
    gantryGroup.add(ledHousing);

    const chevL = new THREE.Mesh(ledBarGeo, ledGreenMat);
    chevL.position.set(lx - 0.11, 6.06, 0.59);
    chevL.rotation.z = -0.65;
    const chevR = new THREE.Mesh(ledBarGeo, ledGreenMat);
    chevR.position.set(lx + 0.11, 6.06, 0.59);
    chevR.rotation.z = 0.65;
    gantryGroup.add(chevL, chevR);

    const camGroup = new THREE.Group();
    camGroup.position.set(lx, 6.18, 0.66);

    const mount = new THREE.Mesh(camMountGeo, silverSteelMat);
    mount.position.set(0, 0.32, -0.1);
    camGroup.add(mount);

    const head = new THREE.Group();
    head.rotation.x = 0.58;

    const body = new THREE.Mesh(camBodyGeo, whiteSteelMat);
    body.castShadow = true;
    const hood = new THREE.Mesh(camHoodGeo, silverSteelMat);
    hood.position.set(0, 0.18, 0.04);
    const lens = new THREE.Mesh(camLensGeo, darkLensMat);
    lens.position.set(0, -0.02, 0.42);
    const statusLed = new THREE.Mesh(new THREE.SphereGeometry(0.035, 8, 8), ledGreenMat);
    statusLed.position.set(0.14, 0.08, 0.38);

    head.add(body, hood, lens, statusLed);
    camGroup.add(head);
    gantryGroup.add(camGroup);

    const cone = new THREE.Mesh(fovConeGeo, fovConeMat);
    cone.position.set(lx, 3.15, 4.15);
    cone.rotation.x = -0.94;
    fovGroup.add(cone);
  }
  gantryGroup.add(fovGroup);
  scene.add(gantryGroup);

  // Illuminated Toll Booths & Red/White Barrier Arms
  const boothGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0x38bdf8,
    emissive: 0x0ea5e9,
    emissiveIntensity: 0.35,
    roughness: 0.08,
    metalness: 0.24,
    transparent: true,
    opacity: 0.72,
    clearcoat: 1.0
  });
  const barrierTex = createBarrierTexture();
  disposable.texs.push(barrierTex);
  const barrierMat = new THREE.MeshStandardMaterial({
    map: barrierTex,
    roughness: 0.32
  });
  const barrierPostMat = new THREE.MeshStandardMaterial({
    color: 0xf59e0b,
    roughness: 0.34,
    metalness: 0.22
  });
  disposable.mats.push(boothGlassMat, barrierMat, barrierPostMat);

  const islandGeo = new THREE.BoxGeometry(2.3, 0.32, 7.6);
  const boothBaseGeo = new THREE.BoxGeometry(1.72, 1.05, 3.1);
  const boothGlassGeo = new THREE.BoxGeometry(1.66, 1.25, 2.95);
  const boothRoofGeo = new THREE.BoxGeometry(2.25, 0.22, 3.85);
  const armPostGeo = new THREE.BoxGeometry(0.36, 1.08, 0.36);
  const armPoleGeo = new THREE.CylinderGeometry(0.055, 0.055, 3.55, 8);
  disposable.geos.push(islandGeo, boothBaseGeo, boothGlassGeo, boothRoofGeo, armPostGeo, armPoleGeo);

  for (const side of [-1, 1]) {
    const ix = side * 11.45;
    const island = new THREE.Mesh(islandGeo, concreteMat);
    island.position.set(ix, 0.16, -11.4);
    island.castShadow = true;
    island.receiveShadow = true;
    scene.add(island);

    const boothBase = new THREE.Mesh(boothBaseGeo, whiteSteelMat);
    boothBase.position.set(ix, 0.84, -11.6);
    boothBase.castShadow = true;
    scene.add(boothBase);

    const boothGlass = new THREE.Mesh(boothGlassGeo, boothGlassMat);
    boothGlass.position.set(ix, 1.98, -11.6);
    scene.add(boothGlass);

    const boothRoof = new THREE.Mesh(boothRoofGeo, silverSteelMat);
    boothRoof.position.set(ix, 2.7, -11.6);
    boothRoof.castShadow = true;
    scene.add(boothRoof);

    const armPed = new THREE.Mesh(armPostGeo, barrierPostMat);
    armPed.position.set(side * 9.85, 0.56, -9.2);
    armPed.castShadow = true;
    scene.add(armPed);

    const armPole = new THREE.Mesh(armPoleGeo, barrierMat);
    armPole.position.set(side * 9.35, 2.48, -9.2);
    armPole.rotation.z = side * 0.24;
    armPole.castShadow = true;
    scene.add(armPole);
  }

  // Vivid Glowing Two-Gate Laser Curtains (Emerald #10B981 & Amber #F59E0B)
  function buildScanGate(zPos, hexStr, numColor) {
    const gateGroup = new THREE.Group();
    gateGroup.position.set(0, 0, zPos);

    const barGeo = new THREE.BoxGeometry(18.2, 0.12, 0.4);
    const barMat = new THREE.MeshStandardMaterial({
      color: numColor,
      emissive: numColor,
      emissiveIntensity: 2.2,
      roughness: 0.15
    });
    track(barGeo, barMat);
    const bar = new THREE.Mesh(barGeo, barMat);
    bar.position.set(0, 0.08, 0);
    gateGroup.add(bar);

    const curtainTex = createScanCurtainTexture(hexStr);
    disposable.texs.push(curtainTex);
    const curtainGeo = new THREE.PlaneGeometry(18.0, 3.75);
    const curtainMat = new THREE.MeshBasicMaterial({
      color: numColor,
      map: curtainTex,
      transparent: true,
      opacity: 0.36,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    track(curtainGeo, curtainMat);
    const curtain = new THREE.Mesh(curtainGeo, curtainMat);
    curtain.position.set(0, 1.92, 0);
    gateGroup.add(curtain);

    const pulseGeo = new THREE.BoxGeometry(18.0, 0.1, 0.1);
    const pulseMat = new THREE.MeshBasicMaterial({
      color: numColor,
      transparent: true,
      opacity: 0.95,
      blending: THREE.AdditiveBlending
    });
    track(pulseGeo, pulseMat);
    const scanBeam = new THREE.Mesh(pulseGeo, pulseMat);
    scanBeam.position.set(0, 0.4, 0);
    gateGroup.add(scanBeam);

    const topLineGeo = new THREE.BoxGeometry(18.1, 0.08, 0.08);
    const topLineMat = new THREE.MeshBasicMaterial({
      color: numColor,
      transparent: true,
      opacity: 0.98
    });
    track(topLineGeo, topLineMat);
    const topLine = new THREE.Mesh(topLineGeo, topLineMat);
    topLine.position.set(0, 3.78, 0);
    gateGroup.add(topLine);

    const postGeo = new THREE.CylinderGeometry(0.11, 0.14, 3.85, 12);
    const capGeo = new THREE.SphereGeometry(0.21, 12, 10);
    disposable.geos.push(postGeo, capGeo);
    for (const sx of [-9.55, 9.55]) {
      const post = new THREE.Mesh(postGeo, whiteSteelMat);
      post.position.set(sx, 1.92, 0);
      post.castShadow = true;
      gateGroup.add(post);

      const cap = new THREE.Mesh(capGeo, barMat);
      cap.position.set(sx, 3.94, 0);
      gateGroup.add(cap);
    }

    scene.add(gateGroup);
    return { gateGroup, curtainMat, barMat, scanBeam, pulseMat };
  }

  const entryGate = buildScanGate(-4.5, '#10B981', 0x10b981);
  const exitGate = buildScanGate(4.5, '#F59E0B', 0xf59e0b);

  return { fovGroup, entryGate, exitGate, disposable };
}

function deOverlapLabels(items, width, height) {
  items.sort((a, b) => {
    if (a.priority !== b.priority) return b.priority - a.priority;
    return a.depth - b.depth;
  });

  const placed = [];
  const padX = 10;
  const padTop = 10;
  const padBottom = 10;
  const gap = 5;

  for (const item of items) {
    const halfW = item.w * 0.5;
    let cx = Math.max(padX + halfW, Math.min(width - padX - halfW, item.x));
    let bottomY = Math.max(padTop + item.h, Math.min(height - padBottom, item.y));

    let fits = true;
    for (let attempt = 0; attempt < 18; attempt++) {
      let collided = null;
      const topY = bottomY - item.h;
      const leftX = cx - halfW;
      const rightX = cx + halfW;

      for (const p of placed) {
        const horizOverlap = leftX < p.right + gap && rightX > p.left - gap;
        const vertOverlap = topY < p.bottom + gap && bottomY > p.top - gap;
        if (horizOverlap && vertOverlap) {
          collided = p;
          break;
        }
      }
      if (!collided) break;

      const upCandidate = collided.top - gap;
      if (upCandidate - item.h >= padTop) {
        bottomY = upCandidate;
      } else {
        const downCandidate = collided.bottom + gap + item.h;
        if (downCandidate <= height - padBottom) {
          bottomY = downCandidate;
        } else {
          fits = false;
          break;
        }
      }
    }

    if (fits) {
      const topY = bottomY - item.h;
      const leftX = cx - halfW;
      const rightX = cx + halfW;
      for (const p of placed) {
        if (leftX < p.right + 2 && rightX > p.left - 2 && topY < p.bottom + 2 && bottomY > p.top - 2) {
          fits = false;
          break;
        }
      }
      if (fits) {
        item.finalX = cx;
        item.finalY = bottomY;
        item.visible = true;
        placed.push({ left: leftX, right: rightX, top: topY, bottom: bottomY });
      }
    }
    if (!fits) {
      item.visible = false;
    }
  }
}

export function mountTollTwin3D(containerEl, hudCallbacks) {
  if (!containerEl) {
    throw new Error('mountTollTwin3D requires a valid container element');
  }
  ensureStyles();

  const callbacks = hudCallbacks || {};
  const computedPos = typeof window !== 'undefined' ? window.getComputedStyle(containerEl).position : 'static';
  if (computedPos === 'static') {
    containerEl.style.position = 'relative';
  }
  containerEl.innerHTML = '';

  const width = Math.max(containerEl.clientWidth || 720, 320);
  const height = Math.max(containerEl.clientHeight || 460, 280);

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance'
    });
  } catch (err) {
    const fallback = document.createElement('div');
    fallback.style.cssText = 'padding:24px;color:#F8FAFC;background:#070E20;border:1px solid rgba(125,211,252,0.35);border-radius:12px;font-size:13px;';
    fallback.textContent = 'Trình duyệt hiện chưa hỗ trợ WebGL2 cho mô phỏng 3D.';
    containerEl.appendChild(fallback);
    return {
      setPreset: () => {},
      toggleBoxes: () => false,
      toggleFov: () => false,
      togglePause: () => true,
      zoom: () => {},
      labels: TWIN_CAMERA_LABELS,
      dispose: () => { containerEl.innerHTML = ''; }
    };
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(width, height);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.22;
  renderer.domElement.style.display = 'block';
  renderer.domElement.style.width = '100%';
  renderer.domElement.style.height = '100%';
  containerEl.appendChild(renderer.domElement);

  const labelLayer = document.createElement('div');
  labelLayer.className = 'twin-labels';
  containerEl.appendChild(labelLayer);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x070e20);
  scene.fog = new THREE.Fog(0x153c72, 48, 138);

  const camera = new THREE.PerspectiveCamera(44, width / height, 0.25, 180);

  // All 4 presets keep BOTH Entry (z=-4.5) and Exit (z=+4.5) gates clearly framed
  const PRESETS = {
    iso: { pos: new THREE.Vector3(21.0, 15.6, 20.4), target: new THREE.Vector3(0, 1.35, -0.4) },
    gantry: { pos: new THREE.Vector3(1.2, 8.4, -15.4), target: new THREE.Vector3(0, 1.0, 4.5) },
    side: { pos: new THREE.Vector3(29.0, 7.6, 0.4), target: new THREE.Vector3(0, 1.9, -0.8) },
    top: { pos: new THREE.Vector3(0.01, 35.0, 2.4), target: new THREE.Vector3(0, 0, -0.4) }
  };

  camera.position.copy(PRESETS.iso.pos);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(PRESETS.iso.target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.maxPolarAngle = Math.PI / 2.12;
  controls.minDistance = 12;
  controls.maxDistance = 54;
  controls.update();

  // Luminous Sapphire-Aurora Showroom Studio Lighting Rig
  const hemiLight = new THREE.HemisphereLight(0xbce3ff, 0x1e2d56, 1.48);
  hemiLight.position.set(0, 34, 0);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xffffff, 2.35);
  keyLight.position.set(22, 36, 22);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.width = 2048;
  keyLight.shadow.mapSize.height = 2048;
  keyLight.shadow.camera.near = 6;
  keyLight.shadow.camera.far = 98;
  keyLight.shadow.camera.left = -28;
  keyLight.shadow.camera.right = 28;
  keyLight.shadow.camera.top = 34;
  keyLight.shadow.camera.bottom = -34;
  keyLight.shadow.bias = -0.0004;
  keyLight.shadow.normalBias = 0.02;
  scene.add(keyLight);

  const skyRimLight = new THREE.DirectionalLight(0x7dd3fc, 1.15);
  skyRimLight.position.set(-24, 20, -20);
  scene.add(skyRimLight);

  const indigoRimLight = new THREE.DirectionalLight(0x818cf8, 0.88);
  indigoRimLight.position.set(18, 14, -24);
  scene.add(indigoRimLight);

  const gantrySpotGlow = new THREE.PointLight(0x7dd3fc, 28, 38, 1.35);
  gantrySpotGlow.position.set(0, 7.2, -5.5);
  scene.add(gantrySpotGlow);

  const plaza = buildRoadAndPlaza(scene);

  function createGateBadge(text, extraClass) {
    const el = document.createElement('div');
    el.className = `twin-badge twin-badge-gate ${extraClass}`;
    el.textContent = text;
    labelLayer.appendChild(el);
    return el;
  }

  const entryBadgeEl = createGateBadge('CỔNG VÀO (ENTRY)', 'twin-badge-entry');
  const exitBadgeEl = createGateBadge('CỔNG RA (EXIT)', 'twin-badge-exit');

  // All 6 VN-6 vehicle classes across 4 lanes
  const fleetSpecs = [
    { cls: 'container_trailer', lane: 0, x: -6.5, dir: 1, z: -1.2, speed: 4.3, id: 101 },
    { cls: 'truck', lane: 0, x: -6.5, dir: 1, z: -22.5, speed: 4.9, id: 102 },
    { cls: 'car', lane: 1, x: -2.3, dir: 1, z: 7.4, speed: 6.4, id: 103 },
    { cls: 'motorbike', lane: 1, x: -1.65, dir: 1, z: -6.8, speed: 6.1, id: 104 },
    { cls: 'bicycle', lane: 1, x: -3.25, dir: 1, z: -15.8, speed: 3.4, id: 105 },
    { cls: 'car', lane: 2, x: 2.3, dir: -1, z: 2.2, speed: 6.6, id: 106 },
    { cls: 'motorbike', lane: 2, x: 3.05, dir: -1, z: 16.5, speed: 5.9, id: 107 },
    { cls: 'bus', lane: 3, x: 6.5, dir: -1, z: 10.5, speed: 4.8, id: 108 },
    { cls: 'container_trailer', lane: 3, x: 6.5, dir: -1, z: -16.5, speed: 4.2, id: 109 }
  ];

  let nextTrackId = 110;
  let inCount = 24;
  let outCount = 19;
  let lastEvent = 'SẴN SÀNG | 2 CỔNG ẢO ĐANG HOẠT ĐỘNG';
  let boxesVisible = true;
  let fovVisible = true;

  const prefersReducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let isPaused = Boolean(prefersReducedMotion);

  const vehicles = fleetSpecs.map((spec, idx) => {
    const inst = createVehicleInstance(spec.cls, idx);
    inst.root.position.set(spec.x, 0.02, spec.z);
    inst.root.rotation.y = spec.dir === 1 ? 0 : Math.PI;
    scene.add(inst.root);

    const badge = document.createElement('div');
    badge.className = 'twin-badge';
    const pal = CLASS_PALETTE[spec.cls] || CLASS_PALETTE.car;
    const mergedTag = spec.cls === 'container_trailer' ? '<span class="twin-badge-merged">HỢP NHẤT</span>' : '';
    badge.innerHTML = `<span class="twin-badge-dot" style="background:${pal.hex};color:${pal.hex}"></span><span class="twin-badge-txt">#${spec.id} ${pal.label}</span>${mergedTag}`;
    labelLayer.appendChild(badge);

    return {
      ...spec,
      clsLabel: pal.label,
      inst,
      badge,
      badgeTextEl: badge.querySelector('.twin-badge-txt'),
      crossedEntry: spec.dir === 1 ? spec.z > -4.5 : spec.z < -4.5,
      crossedExit: spec.dir === 1 ? spec.z > 4.5 : spec.z < 4.5,
      flashType: null,
      flashTimer: 0
    };
  });

  let activeTransition = null;
  const cancelTransition = () => {
    activeTransition = null;
  };
  controls.addEventListener('start', cancelTransition);

  // Sync host camera control labels to clean Vietnamese if present; render inline toolbar if standalone
  const hostPresetBtns = typeof document !== 'undefined' ? Array.from(document.querySelectorAll('[data-twin-preset]')) : [];
  const hostBoxesBtn = typeof document !== 'undefined' ? document.getElementById('btnTwinBoxes') : null;
  const hostPauseBtn = typeof document !== 'undefined' ? document.getElementById('btnTwinPause') : null;

  if (hostPresetBtns.length > 0) {
    for (const btn of hostPresetBtns) {
      const key = btn.getAttribute('data-twin-preset');
      if (key && TWIN_CAMERA_LABELS[key]) {
        btn.textContent = TWIN_CAMERA_LABELS[key];
      }
    }
    if (hostBoxesBtn) {
      hostBoxesBtn.textContent = boxesVisible ? TWIN_CAMERA_LABELS.boxesOn : TWIN_CAMERA_LABELS.boxesOff;
    }
    if (hostPauseBtn) {
      hostPauseBtn.textContent = isPaused ? TWIN_CAMERA_LABELS.resume : TWIN_CAMERA_LABELS.pause;
    }
  } else if (typeof document !== 'undefined') {
    const bar = document.createElement('div');
    bar.className = 'twin-inline-bar';
    const presetDefs = [
      ['iso', TWIN_CAMERA_LABELS.iso],
      ['gantry', TWIN_CAMERA_LABELS.gantry],
      ['top', TWIN_CAMERA_LABELS.top]
    ];
    const inlinePresetBtns = [];
    for (const [key, label] of presetDefs) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `twin-inline-btn${key === 'iso' ? ' is-active' : ''}`;
      b.textContent = label;
      b.addEventListener('click', () => {
        for (const other of inlinePresetBtns) other.classList.toggle('is-active', other === b);
        const preset = PRESETS[key] || PRESETS.iso;
        activeTransition = { pos: preset.pos.clone(), target: preset.target.clone() };
      });
      inlinePresetBtns.push(b);
      bar.appendChild(b);
    }

    const btnBox = document.createElement('button');
    btnBox.type = 'button';
    btnBox.className = 'twin-inline-btn is-active';
    btnBox.textContent = TWIN_CAMERA_LABELS.boxesOn;
    btnBox.addEventListener('click', () => {
      boxesVisible = !boxesVisible;
      for (const v of vehicles) {
        v.inst.bboxWire.visible = boxesVisible;
        v.inst.footprint.visible = boxesVisible;
      }
      btnBox.classList.toggle('is-active', boxesVisible);
      btnBox.textContent = boxesVisible ? TWIN_CAMERA_LABELS.boxesOn : TWIN_CAMERA_LABELS.boxesOff;
    });
    bar.appendChild(btnBox);

    const btnPause = document.createElement('button');
    btnPause.type = 'button';
    btnPause.className = 'twin-inline-btn';
    btnPause.textContent = isPaused ? TWIN_CAMERA_LABELS.resume : TWIN_CAMERA_LABELS.pause;
    btnPause.addEventListener('click', () => {
      isPaused = !isPaused;
      btnPause.classList.toggle('is-active', isPaused);
      btnPause.textContent = isPaused ? TWIN_CAMERA_LABELS.resume : TWIN_CAMERA_LABELS.pause;
    });
    bar.appendChild(btnPause);
    containerEl.appendChild(bar);
  }

  const projVec = new THREE.Vector3();
  const entryWorldPos = new THREE.Vector3(-9.55, 4.3, -4.5);
  const exitWorldPos = new THREE.Vector3(9.55, 4.3, 4.5);

  function updateProjectedLabels(vw, vh) {
    const labelItems = [];

    const pushLabel = (el, worldPos, priority) => {
      projVec.copy(worldPos).project(camera);
      if (projVec.z < -1 || projVec.z > 1) {
        el.style.display = 'none';
        return;
      }
      const sx = (projVec.x * 0.5 + 0.5) * vw;
      const sy = (-projVec.y * 0.5 + 0.5) * vh;
      if (sx < -60 || sx > vw + 60 || sy < -40 || sy > vh + 40) {
        el.style.display = 'none';
        return;
      }
      el.style.display = 'inline-flex';
      const w = el.offsetWidth || 108;
      const h = el.offsetHeight || 24;
      labelItems.push({ el, x: sx, y: sy, w, h, depth: projVec.z, priority, visible: true });
    };

    pushLabel(entryBadgeEl, entryWorldPos, 10);
    pushLabel(exitBadgeEl, exitWorldPos, 10);

    for (const v of vehicles) {
      if (Math.abs(v.z) > 22.5) {
        v.badge.style.display = 'none';
        continue;
      }
      const worldTop = new THREE.Vector3(v.x, v.inst.labelY, v.z);
      const priority = v.cls === 'container_trailer' ? 5 : 2;
      pushLabel(v.badge, worldTop, priority);
    }

    deOverlapLabels(labelItems, vw, vh);

    for (const item of labelItems) {
      if (!item.visible) {
        item.el.style.display = 'none';
      } else {
        item.el.style.display = 'inline-flex';
        item.el.style.transform = `translate(${item.finalX.toFixed(1)}px, ${item.finalY.toFixed(1)}px) translate(-50%, -100%)`;
      }
    }
  }

  let disposed = false;
  let rafId = 0;
  let lastTime = performance.now();
  let elapsed = 0;
  let hudAccum = 0;
  let fpsSmooth = 60;
  let gatePulseEntry = 0;
  let gatePulseExit = 0;

  function emitHud() {
    if (typeof callbacks.onUpdate === 'function') {
      const activeTracks = vehicles.filter((v) => Math.abs(v.z) <= 24).length;
      callbacks.onUpdate({
        inCount,
        outCount,
        activeTracks,
        fps: Math.round(fpsSmooth),
        lastEvent
      });
    }
  }

  function stepVehicles(dt) {
    for (const v of vehicles) {
      let effectiveSpeed = v.speed;
      for (const other of vehicles) {
        if (other === v || other.lane !== v.lane) continue;
        if (Math.abs(other.x - v.x) > 1.2) continue;
        const aheadDist = (other.z - v.z) * v.dir;
        const minGap = (v.inst.bboxSize[2] + other.inst.bboxSize[2]) * 0.5 + 3.2;
        if (aheadDist > 0 && aheadDist < minGap) {
          effectiveSpeed = Math.min(effectiveSpeed, other.speed * 0.85);
        }
      }

      const prevZ = v.z;
      v.z += v.dir * effectiveSpeed * dt;
      v.inst.root.position.z = v.z;

      if (v.dir === 1) {
        if (!v.crossedEntry && prevZ <= -4.5 && v.z > -4.5) {
          v.crossedEntry = true;
          v.flashType = 'entry';
          v.flashTimer = 1.05;
          gatePulseEntry = 1.0;
          lastEvent = `CỔNG VÀO #${v.id} ${v.clsLabel} (VÀO)`;
          emitHud();
        }
        if (!v.crossedExit && prevZ <= 4.5 && v.z > 4.5) {
          v.crossedExit = true;
          v.flashType = 'exit';
          v.flashTimer = 1.15;
          gatePulseExit = 1.0;
          inCount += 1;
          lastEvent = `ĐẾM +1 VÀO | #${v.id} ${v.clsLabel}${v.cls === 'container_trailer' ? ' [HỢP NHẤT]' : ''}`;
          emitHud();
        }
      } else {
        if (!v.crossedExit && prevZ >= 4.5 && v.z < 4.5) {
          v.crossedExit = true;
          v.flashType = 'exit';
          v.flashTimer = 1.05;
          gatePulseExit = 1.0;
          lastEvent = `CỔNG RA #${v.id} ${v.clsLabel} (RA)`;
          emitHud();
        }
        if (!v.crossedEntry && prevZ >= -4.5 && v.z < -4.5) {
          v.crossedEntry = true;
          v.flashType = 'entry';
          v.flashTimer = 1.15;
          gatePulseEntry = 1.0;
          outCount += 1;
          lastEvent = `ĐẾM +1 RA | #${v.id} ${v.clsLabel}${v.cls === 'container_trailer' ? ' [HỢP NHẤT]' : ''}`;
          emitHud();
        }
      }

      if (v.dir === 1 && v.z > 29.5) {
        v.z = -30.5;
        v.inst.root.position.z = v.z;
        v.crossedEntry = false;
        v.crossedExit = false;
        v.id = nextTrackId++;
        if (v.badgeTextEl) v.badgeTextEl.textContent = `#${v.id} ${v.clsLabel}`;
      } else if (v.dir === -1 && v.z < -29.5) {
        v.z = 30.5;
        v.inst.root.position.z = v.z;
        v.crossedEntry = false;
        v.crossedExit = false;
        v.id = nextTrackId++;
        if (v.badgeTextEl) v.badgeTextEl.textContent = `#${v.id} ${v.clsLabel}`;
      }

      if (v.flashTimer > 0) {
        v.flashTimer = Math.max(0, v.flashTimer - dt);
        const flashHex = v.flashType === 'entry' ? 0x10b981 : 0xf59e0b;
        v.inst.lineMat.color.setHex(flashHex);
        v.inst.footprintMat.color.setHex(flashHex);
        v.inst.footprintMat.opacity = 0.28;
        v.badge.classList.toggle('twin-badge-flash-entry', v.flashType === 'entry');
        v.badge.classList.toggle('twin-badge-flash-exit', v.flashType === 'exit');
      } else if (v.flashType !== null) {
        v.flashType = null;
        v.inst.lineMat.color.setHex(v.inst.baseColor);
        v.inst.footprintMat.color.setHex(v.inst.baseColor);
        v.inst.footprintMat.opacity = v.cls === 'container_trailer' ? 0.18 : 0.1;
        v.badge.classList.remove('twin-badge-flash-entry', 'twin-badge-flash-exit');
      }
    }
  }

  function animate(now) {
    if (disposed) return;
    rafId = requestAnimationFrame(animate);

    const rawDt = (now - lastTime) / 1000;
    lastTime = now;
    const dt = Math.min(Math.max(rawDt, 0.001), 0.05);
    elapsed += dt;
    fpsSmooth = fpsSmooth * 0.9 + (1 / Math.max(rawDt, 0.004)) * 0.1;

    if (activeTransition) {
      const k = 1 - Math.exp(-7.5 * dt);
      camera.position.lerp(activeTransition.pos, k);
      controls.target.lerp(activeTransition.target, k);
      if (
        camera.position.distanceTo(activeTransition.pos) < 0.06 &&
        controls.target.distanceTo(activeTransition.target) < 0.06
      ) {
        camera.position.copy(activeTransition.pos);
        controls.target.copy(activeTransition.target);
        activeTransition = null;
      }
    }

    if (!isPaused) {
      stepVehicles(dt);
    }

    // Animated laser scan pulse sweeping vertically on both gates
    const sweepEntry = 0.25 + ((elapsed * 1.45) % 1) * 3.35;
    const sweepExit = 0.25 + (((elapsed * 1.45) + 0.5) % 1) * 3.35;
    plaza.entryGate.scanBeam.position.y = sweepEntry;
    plaza.exitGate.scanBeam.position.y = sweepExit;

    gatePulseEntry = Math.max(0, gatePulseEntry - dt * 1.8);
    gatePulseExit = Math.max(0, gatePulseExit - dt * 1.8);
    plaza.entryGate.curtainMat.opacity = 0.34 + gatePulseEntry * 0.3;
    plaza.exitGate.curtainMat.opacity = 0.34 + gatePulseExit * 0.3;
    plaza.entryGate.pulseMat.opacity = 0.8 + gatePulseEntry * 0.2;
    plaza.exitGate.pulseMat.opacity = 0.8 + gatePulseExit * 0.2;

    controls.update();
    renderer.render(scene, camera);

    const curW = containerEl.clientWidth || width;
    const curH = containerEl.clientHeight || height;
    updateProjectedLabels(curW, curH);

    hudAccum += dt;
    if (hudAccum >= 0.25) {
      hudAccum = 0;
      emitHud();
    }
  }

  let resizeObserver = null;
  function handleResize() {
    if (disposed) return;
    const nw = Math.max(containerEl.clientWidth || 320, 200);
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

  emitHud();
  rafId = requestAnimationFrame(animate);

  return {
    labels: TWIN_CAMERA_LABELS,
    setPreset(name) {
      const preset = PRESETS[name] || PRESETS.iso;
      activeTransition = {
        pos: preset.pos.clone(),
        target: preset.target.clone()
      };
    },
    toggleBoxes() {
      boxesVisible = !boxesVisible;
      for (const v of vehicles) {
        v.inst.bboxWire.visible = boxesVisible;
        v.inst.footprint.visible = boxesVisible;
      }
      if (hostBoxesBtn) {
        hostBoxesBtn.textContent = boxesVisible ? TWIN_CAMERA_LABELS.boxesOn : TWIN_CAMERA_LABELS.boxesOff;
      }
      return boxesVisible;
    },
    toggleFov() {
      fovVisible = !fovVisible;
      plaza.fovGroup.visible = fovVisible;
      return fovVisible;
    },
    togglePause() {
      isPaused = !isPaused;
      if (hostPauseBtn) {
        hostPauseBtn.textContent = isPaused ? TWIN_CAMERA_LABELS.resume : TWIN_CAMERA_LABELS.pause;
      }
      return isPaused;
    },
    zoom(delta) {
      activeTransition = null;
      const offset = camera.position.clone().sub(controls.target);
      const currentDist = offset.length();
      const factor = delta > 0 ? 1.18 : 0.84;
      const nextDist = Math.max(controls.minDistance, Math.min(controls.maxDistance, currentDist * factor));
      offset.setLength(nextDist);
      camera.position.copy(controls.target).add(offset);
      controls.update();
    },
    dispose() {
      disposed = true;
      cancelAnimationFrame(rafId);
      if (resizeObserver) resizeObserver.disconnect();
      else window.removeEventListener('resize', handleResize);
      controls.removeEventListener('start', cancelTransition);
      controls.dispose();

      for (const g of plaza.disposable.geos) g.dispose();
      for (const m of plaza.disposable.mats) m.dispose();
      for (const t of plaza.disposable.texs) t.dispose();
      for (const v of vehicles) {
        v.inst.root.traverse((obj) => {
          if (obj.geometry) obj.geometry.dispose();
          if (obj.material && !Array.isArray(obj.material)) obj.material.dispose();
        });
      }
      renderer.dispose();
      containerEl.innerHTML = '';
    }
  };
}
