import * as THREE from 'three';

const SHARED = {
  tireMat: new THREE.MeshStandardMaterial({
    color: 0x0b1220,
    roughness: 0.82,
    metalness: 0.16
  }),
  hubMat: new THREE.MeshStandardMaterial({
    color: 0xe2e8f0,
    roughness: 0.22,
    metalness: 0.85
  }),
  glassMat: new THREE.MeshPhysicalMaterial({
    color: 0x0f2744,
    emissive: 0x1e3a8a,
    emissiveIntensity: 0.2,
    roughness: 0.06,
    metalness: 0.52,
    clearcoat: 1.0,
    clearcoatRoughness: 0.05
  }),
  headlightMat: new THREE.MeshStandardMaterial({
    color: 0xffffff,
    emissive: 0xe0f2fe,
    emissiveIntensity: 2.2,
    roughness: 0.08
  }),
  headlightBeamMat: new THREE.MeshBasicMaterial({
    color: 0xbae6fd,
    transparent: true,
    opacity: 0.16,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide
  }),
  taillightMat: new THREE.MeshStandardMaterial({
    color: 0xff2e55,
    emissive: 0xf43f5e,
    emissiveIntensity: 2.1,
    roughness: 0.14
  }),
  chromeMat: new THREE.MeshStandardMaterial({
    color: 0xf1f5f9,
    roughness: 0.16,
    metalness: 0.9
  }),
  darkMetalMat: new THREE.MeshStandardMaterial({
    color: 0x334155,
    roughness: 0.38,
    metalness: 0.72
  }),
  riderCoatMat: new THREE.MeshStandardMaterial({
    color: 0x475569,
    roughness: 0.56,
    metalness: 0.12
  }),
  helmetMat: new THREE.MeshStandardMaterial({
    color: 0xf8fafc,
    roughness: 0.18,
    metalness: 0.22
  })
};

export const CLASS_PALETTE = {
  car: { hex: '#38BDF8', num: 0x38bdf8, label: 'Ô tô' },
  motorbike: { hex: '#818CF8', num: 0x818cf8, label: 'Xe máy' },
  bicycle: { hex: '#34D399', num: 0x34d399, label: 'Xe đạp' },
  bus: { hex: '#FBBF24', num: 0xfbbf24, label: 'Xe buýt' },
  truck: { hex: '#FB923C', num: 0xfb923c, label: 'Xe tải' },
  container_trailer: { hex: '#22D3EE', num: 0x22d3ee, label: 'Container' }
};

function makeWheel(radius, width) {
  const wheelGroup = new THREE.Group();
  const tireGeo = new THREE.CylinderGeometry(radius, radius, width, 16);
  tireGeo.rotateZ(Math.PI / 2);
  const tire = new THREE.Mesh(tireGeo, SHARED.tireMat);
  tire.castShadow = true;
  wheelGroup.add(tire);

  const hubGeo = new THREE.CylinderGeometry(radius * 0.52, radius * 0.52, width + 0.02, 12);
  hubGeo.rotateZ(Math.PI / 2);
  const hub = new THREE.Mesh(hubGeo, SHARED.hubMat);
  wheelGroup.add(hub);
  return wheelGroup;
}

function addHeadlightPool(group, width, length, zFront) {
  const beamGeo = new THREE.PlaneGeometry(width, length);
  beamGeo.rotateX(-Math.PI / 2);
  const beam = new THREE.Mesh(beamGeo, SHARED.headlightBeamMat);
  beam.position.set(0, 0.075, zFront + length * 0.5);
  group.add(beam);
}

function addShadows(root) {
  root.traverse((obj) => {
    if (obj.isMesh && obj.material !== SHARED.headlightBeamMat) {
      obj.castShadow = true;
      obj.receiveShadow = true;
    }
  });
}

function buildCar(bodyColor) {
  const g = new THREE.Group();
  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: bodyColor,
    roughness: 0.24,
    metalness: 0.36,
    clearcoat: 0.85,
    clearcoatRoughness: 0.14
  });

  const lower = new THREE.Mesh(new THREE.BoxGeometry(1.86, 0.56, 4.3), bodyMat);
  lower.position.set(0, 0.62, 0);
  g.add(lower);

  const hood = new THREE.Mesh(new THREE.BoxGeometry(1.76, 0.14, 1.35), bodyMat);
  hood.position.set(0, 0.92, 1.25);
  hood.rotation.x = 0.06;
  g.add(hood);

  const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.56, 0.56, 2.05), SHARED.glassMat);
  cabin.position.set(0, 1.16, -0.18);
  g.add(cabin);

  const roof = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.08, 1.48), bodyMat);
  roof.position.set(0, 1.45, -0.22);
  g.add(roof);

  const frontBumper = new THREE.Mesh(new THREE.BoxGeometry(1.88, 0.2, 0.18), SHARED.darkMetalMat);
  frontBumper.position.set(0, 0.44, 2.15);
  g.add(frontBumper);
  const rearBumper = new THREE.Mesh(new THREE.BoxGeometry(1.88, 0.2, 0.18), SHARED.darkMetalMat);
  rearBumper.position.set(0, 0.44, -2.15);
  g.add(rearBumper);

  const hlGeo = new THREE.BoxGeometry(0.38, 0.14, 0.08);
  const hlL = new THREE.Mesh(hlGeo, SHARED.headlightMat);
  hlL.position.set(-0.62, 0.68, 2.16);
  const hlR = hlL.clone();
  hlR.position.x = 0.62;
  g.add(hlL, hlR);
  addHeadlightPool(g, 1.9, 3.6, 2.16);

  const tlGeo = new THREE.BoxGeometry(0.46, 0.14, 0.08);
  const tlL = new THREE.Mesh(tlGeo, SHARED.taillightMat);
  tlL.position.set(-0.6, 0.72, -2.16);
  const tlR = tlL.clone();
  tlR.position.x = 0.6;
  g.add(tlL, tlR);

  const wheelCoords = [
    [-0.9, 0.34, 1.32],
    [0.9, 0.34, 1.32],
    [-0.9, 0.34, -1.32],
    [0.9, 0.34, -1.32]
  ];
  for (const [wx, wy, wz] of wheelCoords) {
    const w = makeWheel(0.34, 0.24);
    w.position.set(wx, wy, wz);
    g.add(w);
  }

  addShadows(g);
  return { mesh: g, bboxSize: [2.04, 1.62, 4.55], labelY: 1.88 };
}

function buildMotorbike(accentColor) {
  const g = new THREE.Group();
  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: accentColor,
    roughness: 0.26,
    metalness: 0.34,
    clearcoat: 0.75
  });

  const chassis = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.46, 1.62), bodyMat);
  chassis.position.set(0, 0.58, -0.05);
  g.add(chassis);

  const fairing = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.62, 0.34), bodyMat);
  fairing.position.set(0, 0.88, 0.62);
  fairing.rotation.x = -0.22;
  g.add(fairing);

  const bar = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.78, 8), SHARED.chromeMat);
  bar.rotation.z = Math.PI / 2;
  bar.position.set(0, 1.18, 0.56);
  g.add(bar);

  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.14, 0.78), SHARED.tireMat);
  seat.position.set(0, 0.86, -0.25);
  g.add(seat);

  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.58, 0.32), SHARED.riderCoatMat);
  torso.position.set(0, 1.24, -0.14);
  torso.rotation.x = 0.18;
  g.add(torso);

  const helmet = new THREE.Mesh(new THREE.SphereGeometry(0.18, 14, 12), SHARED.helmetMat);
  helmet.position.set(0, 1.66, -0.05);
  g.add(helmet);

  const hl = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.14, 0.1), SHARED.headlightMat);
  hl.position.set(0, 0.96, 0.8);
  g.add(hl);
  addHeadlightPool(g, 0.85, 2.2, 0.8);

  const tl = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.11, 0.08), SHARED.taillightMat);
  tl.position.set(0, 0.76, -0.88);
  g.add(tl);

  const fw = makeWheel(0.3, 0.14);
  fw.position.set(0, 0.3, 0.68);
  const rw = makeWheel(0.3, 0.16);
  rw.position.set(0, 0.3, -0.68);
  g.add(fw, rw);

  addShadows(g);
  return { mesh: g, bboxSize: [0.92, 1.92, 2.05], labelY: 2.12 };
}

function buildBicycle() {
  const g = new THREE.Group();
  const frameMat = new THREE.MeshStandardMaterial({
    color: 0x10b981,
    roughness: 0.28,
    metalness: 0.52
  });
  const riderMat = new THREE.MeshStandardMaterial({
    color: 0x14b8a6,
    roughness: 0.62,
    metalness: 0.08
  });

  const topTube = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 0.96, 8), frameMat);
  topTube.rotation.x = Math.PI / 2;
  topTube.position.set(0, 0.72, 0.0);
  g.add(topTube);

  const downTube = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 1.0, 8), frameMat);
  downTube.rotation.x = 1.02;
  downTube.position.set(0, 0.56, 0.1);
  g.add(downTube);

  const fork = new THREE.Mesh(new THREE.CylinderGeometry(0.024, 0.024, 0.72, 8), SHARED.chromeMat);
  fork.rotation.x = -0.24;
  fork.position.set(0, 0.66, 0.52);
  g.add(fork);

  const handlebar = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.58, 8), SHARED.darkMetalMat);
  handlebar.rotation.z = Math.PI / 2;
  handlebar.position.set(0, 1.02, 0.46);
  g.add(handlebar);

  const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.06, 8, 8), SHARED.headlightMat);
  lamp.position.set(0, 1.0, 0.54);
  g.add(lamp);

  const reflector = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.08, 0.06), SHARED.taillightMat);
  reflector.position.set(0, 0.72, -0.58);
  g.add(reflector);

  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.54, 0.24), riderMat);
  torso.position.set(0, 1.24, -0.04);
  torso.rotation.x = 0.3;
  g.add(torso);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.15, 12, 10), SHARED.helmetMat);
  head.position.set(0, 1.62, 0.08);
  g.add(head);

  const fw = makeWheel(0.34, 0.07);
  fw.position.set(0, 0.34, 0.58);
  const rw = makeWheel(0.34, 0.07);
  rw.position.set(0, 0.34, -0.58);
  g.add(fw, rw);

  addShadows(g);
  return { mesh: g, bboxSize: [0.76, 1.84, 1.92], labelY: 2.04 };
}

function buildBus(bodyColor) {
  const g = new THREE.Group();
  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: bodyColor,
    roughness: 0.26,
    metalness: 0.24,
    clearcoat: 0.72
  });
  const stripeMat = new THREE.MeshStandardMaterial({
    color: 0xe2e8f0,
    roughness: 0.32
  });
  const warmCabinGlass = new THREE.MeshStandardMaterial({
    color: 0x16325b,
    emissive: 0x38bdf8,
    emissiveIntensity: 0.26,
    roughness: 0.1,
    metalness: 0.38
  });

  const coach = new THREE.Mesh(new THREE.BoxGeometry(2.42, 2.48, 8.6), bodyMat);
  coach.position.set(0, 1.68, 0);
  g.add(coach);

  const belt = new THREE.Mesh(new THREE.BoxGeometry(2.46, 0.24, 8.62), stripeMat);
  belt.position.set(0, 1.28, 0);
  g.add(belt);

  const sideWindows = new THREE.Mesh(new THREE.BoxGeometry(2.45, 0.92, 7.6), warmCabinGlass);
  sideWindows.position.set(0, 2.12, -0.1);
  g.add(sideWindows);

  const frontGlass = new THREE.Mesh(new THREE.BoxGeometry(2.24, 1.32, 0.12), SHARED.glassMat);
  frontGlass.position.set(0, 2.0, 4.3);
  g.add(frontGlass);

  const acUnit = new THREE.Mesh(new THREE.BoxGeometry(1.42, 0.32, 3.2), stripeMat);
  acUnit.position.set(0, 3.06, -0.2);
  g.add(acUnit);

  const hlGeo = new THREE.BoxGeometry(0.42, 0.18, 0.08);
  const hlL = new THREE.Mesh(hlGeo, SHARED.headlightMat);
  hlL.position.set(-0.84, 0.78, 4.31);
  const hlR = hlL.clone();
  hlR.position.x = 0.84;
  g.add(hlL, hlR);
  addHeadlightPool(g, 2.5, 4.4, 4.31);

  const tlL = new THREE.Mesh(hlGeo, SHARED.taillightMat);
  tlL.position.set(-0.86, 0.92, -4.31);
  const tlR = tlL.clone();
  tlR.position.x = 0.86;
  g.add(tlL, tlR);

  const wheelCoords = [
    [-1.16, 0.48, 2.65],
    [1.16, 0.48, 2.65],
    [-1.16, 0.48, -2.55],
    [1.16, 0.48, -2.55]
  ];
  for (const [wx, wy, wz] of wheelCoords) {
    const w = makeWheel(0.48, 0.32);
    w.position.set(wx, wy, wz);
    g.add(w);
  }

  addShadows(g);
  return { mesh: g, bboxSize: [2.62, 3.3, 8.9], labelY: 3.55 };
}

function buildTruck(cabColor) {
  const g = new THREE.Group();
  const cabMat = new THREE.MeshPhysicalMaterial({
    color: cabColor,
    roughness: 0.28,
    metalness: 0.26,
    clearcoat: 0.65
  });
  const cargoMat = new THREE.MeshStandardMaterial({
    color: 0xcbd5e1,
    roughness: 0.48,
    metalness: 0.32
  });

  const rail = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.26, 6.2), SHARED.darkMetalMat);
  rail.position.set(0, 0.66, 0);
  g.add(rail);

  const cab = new THREE.Mesh(new THREE.BoxGeometry(2.14, 1.78, 1.82), cabMat);
  cab.position.set(0, 1.62, 2.18);
  g.add(cab);

  const windshield = new THREE.Mesh(new THREE.BoxGeometry(1.96, 0.72, 0.1), SHARED.glassMat);
  windshield.position.set(0, 1.98, 3.09);
  g.add(windshield);

  const cargo = new THREE.Mesh(new THREE.BoxGeometry(2.28, 2.28, 4.28), cargoMat);
  cargo.position.set(0, 1.96, -1.04);
  g.add(cargo);

  for (let i = -1.6; i <= 1.6; i += 0.8) {
    const rib = new THREE.Mesh(new THREE.BoxGeometry(2.33, 2.22, 0.08), SHARED.chromeMat);
    rib.position.set(0, 1.96, -1.04 + i);
    g.add(rib);
  }

  const hlGeo = new THREE.BoxGeometry(0.38, 0.16, 0.08);
  const hlL = new THREE.Mesh(hlGeo, SHARED.headlightMat);
  hlL.position.set(-0.76, 0.96, 3.1);
  const hlR = hlL.clone();
  hlR.position.x = 0.76;
  g.add(hlL, hlR);
  addHeadlightPool(g, 2.2, 4.0, 3.1);

  const tlL = new THREE.Mesh(hlGeo, SHARED.taillightMat);
  tlL.position.set(-0.84, 0.78, -3.18);
  const tlR = tlL.clone();
  tlR.position.x = 0.84;
  g.add(tlL, tlR);

  const wheelCoords = [
    [-1.06, 0.44, 2.15],
    [1.06, 0.44, 2.15],
    [-1.06, 0.44, -1.92],
    [1.06, 0.44, -1.92]
  ];
  for (const [wx, wy, wz] of wheelCoords) {
    const w = makeWheel(0.44, 0.3);
    w.position.set(wx, wy, wz);
    g.add(w);
  }

  addShadows(g);
  return { mesh: g, bboxSize: [2.48, 3.22, 6.55], labelY: 3.45 };
}

function buildContainerTrailer(containerColor) {
  const g = new THREE.Group();
  const tractorMat = new THREE.MeshPhysicalMaterial({
    color: 0xe2e8f0,
    roughness: 0.24,
    metalness: 0.26,
    clearcoat: 0.78
  });
  const containerMat = new THREE.MeshStandardMaterial({
    color: containerColor,
    roughness: 0.42,
    metalness: 0.38
  });

  const tractorBase = new THREE.Mesh(new THREE.BoxGeometry(2.1, 0.34, 3.4), SHARED.darkMetalMat);
  tractorBase.position.set(0, 0.72, 4.1);
  g.add(tractorBase);

  const cab = new THREE.Mesh(new THREE.BoxGeometry(2.34, 2.26, 2.38), tractorMat);
  cab.position.set(0, 1.98, 4.55);
  g.add(cab);

  const cabWindshield = new THREE.Mesh(new THREE.BoxGeometry(2.14, 0.82, 0.12), SHARED.glassMat);
  cabWindshield.position.set(0, 2.42, 5.74);
  g.add(cabWindshield);

  const aeroDeflector = new THREE.Mesh(new THREE.BoxGeometry(2.1, 0.46, 1.1), tractorMat);
  aeroDeflector.position.set(0, 3.26, 4.2);
  aeroDeflector.rotation.x = 0.25;
  g.add(aeroDeflector);

  const fifthWheel = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.2, 1.4), SHARED.darkMetalMat);
  fifthWheel.position.set(0, 0.94, 2.8);
  g.add(fifthWheel);

  const trailerBed = new THREE.Mesh(new THREE.BoxGeometry(2.38, 0.26, 8.6), SHARED.darkMetalMat);
  trailerBed.position.set(0, 0.98, -1.5);
  g.add(trailerBed);

  const container = new THREE.Mesh(new THREE.BoxGeometry(2.44, 2.58, 8.4), containerMat);
  container.position.set(0, 2.4, -1.52);
  g.add(container);

  const ribMat = new THREE.MeshStandardMaterial({
    color: containerColor,
    roughness: 0.34,
    metalness: 0.48
  });
  for (let z = -5.2; z <= 2.2; z += 0.62) {
    const rib = new THREE.Mesh(new THREE.BoxGeometry(2.51, 2.42, 0.14), ribMat);
    rib.position.set(0, 2.4, z);
    g.add(rib);
  }

  const hlGeo = new THREE.BoxGeometry(0.44, 0.18, 0.08);
  const hlL = new THREE.Mesh(hlGeo, SHARED.headlightMat);
  hlL.position.set(-0.82, 1.05, 5.75);
  const hlR = hlL.clone();
  hlR.position.x = 0.82;
  g.add(hlL, hlR);
  addHeadlightPool(g, 2.6, 4.8, 5.75);

  const tlL = new THREE.Mesh(hlGeo, SHARED.taillightMat);
  tlL.position.set(-0.92, 0.96, -5.82);
  const tlR = tlL.clone();
  tlR.position.x = 0.92;
  g.add(tlL, tlR);

  const wheelZ = [4.85, 3.05, -3.55, -4.85];
  for (const wz of wheelZ) {
    for (const wx of [-1.14, 1.14]) {
      const w = makeWheel(0.48, 0.32);
      w.position.set(wx, 0.48, wz);
      g.add(w);
    }
  }

  addShadows(g);
  return { mesh: g, bboxSize: [2.72, 3.84, 11.9], labelY: 4.18 };
}

export function createVehicleInstance(vehicleClass, variantIndex) {
  const carColors = [0xf8fafc, 0x38bdf8, 0x818cf8, 0x34d399, 0xf43f5e, 0xe2e8f0];
  const motoColors = [0x38bdf8, 0xf43f5e, 0x818cf8, 0xfbbf24];
  const busColors = [0x38bdf8, 0x10b981, 0xf59e0b];
  const truckColors = [0xf97316, 0x38bdf8, 0xfbbf24];
  const containerColors = [0x0ea5e9, 0xf59e0b];

  let built;
  switch (vehicleClass) {
    case 'car':
      built = buildCar(carColors[variantIndex % carColors.length]);
      break;
    case 'motorbike':
      built = buildMotorbike(motoColors[variantIndex % motoColors.length]);
      break;
    case 'bicycle':
      built = buildBicycle();
      break;
    case 'bus':
      built = buildBus(busColors[variantIndex % busColors.length]);
      break;
    case 'truck':
      built = buildTruck(truckColors[variantIndex % truckColors.length]);
      break;
    case 'container_trailer':
    default:
      built = buildContainerTrailer(containerColors[variantIndex % containerColors.length]);
      break;
  }

  const root = new THREE.Group();
  root.add(built.mesh);

  const [bw, bh, bl] = built.bboxSize;
  const boxGeo = new THREE.BoxGeometry(bw, bh, bl);
  const edgesGeo = new THREE.EdgesGeometry(boxGeo);
  boxGeo.dispose();

  const baseColor = (CLASS_PALETTE[vehicleClass] || CLASS_PALETTE.car).num;
  const lineMat = new THREE.LineBasicMaterial({
    color: baseColor,
    transparent: true,
    opacity: vehicleClass === 'container_trailer' ? 0.98 : 0.92
  });
  const bboxWire = new THREE.LineSegments(edgesGeo, lineMat);
  bboxWire.position.set(0, bh * 0.5 + 0.04, 0);
  root.add(bboxWire);

  const footprintGeo = new THREE.PlaneGeometry(bw, bl);
  footprintGeo.rotateX(-Math.PI / 2);
  const footprintMat = new THREE.MeshBasicMaterial({
    color: baseColor,
    transparent: true,
    opacity: vehicleClass === 'container_trailer' ? 0.24 : 0.15,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });
  const footprint = new THREE.Mesh(footprintGeo, footprintMat);
  footprint.position.set(0, 0.06, 0);
  root.add(footprint);

  return {
    root,
    bboxWire,
    lineMat,
    footprint,
    footprintMat,
    baseColor,
    bboxSize: built.bboxSize,
    labelY: built.labelY
  };
}
