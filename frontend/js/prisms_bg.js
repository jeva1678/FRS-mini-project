/**
 * FRS — Three.js 3D Floating Glass Prisms Background (Landing Page '/' Only)
 *
 * Renders 16 frosted glass geometric crystals (Octahedron, Icosahedron, Tetrahedron)
 * arranged around the outer frame so the center hero text stays crisp and uncluttered.
 * Supports smooth camera parallax and proximity rotation acceleration on mouse/touch.
 */
(function () {
  if (typeof window === "undefined" || typeof THREE === "undefined") return;

  const currentPath = window.location ? window.location.pathname : "";
  if (currentPath !== "/" && currentPath !== "/index.html") return;

  let canvas = document.getElementById("bg-matrix-grid");
  if (!canvas) {
    canvas = document.createElement("canvas");
    canvas.id = "bg-matrix-grid";
    document.body.prepend(canvas);
  }

  Object.assign(canvas.style, {
    position: "fixed",
    inset: "0",
    width: "100%",
    height: "100%",
    zIndex: "0",
    pointerEvents: "none",
  });

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      alpha: true,
      antialias: true,
      powerPreference: "high-performance",
    });
  } catch (_) {
    return;
  }

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(
    48,
    Math.max(1, window.innerWidth) / Math.max(1, window.innerHeight),
    0.1,
    100
  );
  camera.position.set(0, 0, 14);

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.setClearColor(0xffffff, 0);

  // Clean lighting for frosted glass against white background
  const ambientLight = new THREE.AmbientLight(0xf8fafc, 1.35);
  scene.add(ambientLight);

  const indigoLight = new THREE.DirectionalLight(0x4f46e5, 1.65);
  indigoLight.position.set(8, 10, 9);
  scene.add(indigoLight);

  const blueLight = new THREE.DirectionalLight(0x1d4ed8, 1.35);
  blueLight.position.set(-9, -7, 7);
  scene.add(blueLight);

  const rimLight = new THREE.DirectionalLight(0xe0e7ff, 1.1);
  rimLight.position.set(0, 8, -8);
  scene.add(rimLight);

  // Geometries: mix of Octahedron, Icosahedron, and Tetrahedron
  const geometries = [
    new THREE.OctahedronGeometry(1, 0),
    new THREE.IcosahedronGeometry(1, 0),
    new THREE.TetrahedronGeometry(1, 0),
  ];

  // Frosted glass material (soft white-blue tint, high transparency, low roughness)
  const glassMaterial = new THREE.MeshPhysicalMaterial({
    color: 0xeef2ff,
    transparent: true,
    opacity: 0.42,
    transmission: 0.72,
    roughness: 0.14,
    metalness: 0.05,
    clearcoat: 1.0,
    clearcoatRoughness: 0.1,
    reflectivity: 0.85,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  const edgeMaterialIndigo = new THREE.LineBasicMaterial({
    color: 0x4f46e5,
    transparent: true,
    opacity: 0.32,
  });

  const edgeMaterialBlue = new THREE.LineBasicMaterial({
    color: 0x1d4ed8,
    transparent: true,
    opacity: 0.28,
  });

  // 16 outer-frame anchors (keeps center hero uncluttered)
  const PRISM_COUNT = 16;
  const prisms = [];
  const tempVec = new THREE.Vector3();

  for (let i = 0; i < PRISM_COUNT; i += 1) {
    const geom = geometries[i % geometries.length];
    const scale = 0.55 + ((i * 37) % 100) / 100 * 0.75; // 0.55 .. 1.30

    const group = new THREE.Group();
    const mesh = new THREE.Mesh(geom, glassMaterial);
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(geom),
      i % 2 === 0 ? edgeMaterialIndigo : edgeMaterialBlue
    );

    group.add(mesh);
    group.add(edges);
    group.scale.setScalar(scale);

    // Distribute around an elliptical outer ring so the center hero remains open
    const angle = (i / PRISM_COUNT) * Math.PI * 2 + (i % 3) * 0.18;
    const radiusX = 5.4 + ((i * 19) % 10) * 0.36;
    const radiusY = 3.1 + ((i * 23) % 10) * 0.24;
    const baseX = Math.cos(angle) * radiusX;
    const baseY = Math.sin(angle) * radiusY;
    const baseZ = -3.8 + ((i * 13) % 9) * 0.72;

    group.position.set(baseX, baseY, baseZ);
    group.rotation.set(i * 0.7, i * 1.1, i * 0.4);
    scene.add(group);

    prisms.push({
      group,
      baseX,
      baseY,
      baseZ,
      floatAmp: 0.18 + (i % 4) * 0.06,
      floatSpeed: 0.55 + (i % 5) * 0.12,
      phase: i * 0.85,
      baseRotX: (i % 2 === 0 ? 1 : -1) * (0.002 + (i % 3) * 0.0008),
      baseRotY: (i % 3 === 0 ? -1 : 1) * (0.0028 + (i % 4) * 0.0007),
      boost: 0,
    });
  }

  let pointerNDCX = 0;
  let pointerNDCY = 0;
  let pointerActive = false;
  let targetCamX = 0;
  let targetCamY = 0;
  let rafId = null;

  function setPointer(clientX, clientY) {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    pointerNDCX = (clientX / w) * 2 - 1;
    pointerNDCY = -((clientY / h) * 2 - 1);
    pointerActive = true;
    targetCamX = pointerNDCX * 0.85;
    targetCamY = pointerNDCY * 0.55;
  }

  function clearPointer() {
    pointerActive = false;
    targetCamX = 0;
    targetCamY = 0;
  }

  window.addEventListener("mousemove", (e) => setPointer(e.clientX, e.clientY), { passive: true });
  window.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches && e.touches[0]) {
        setPointer(e.touches[0].clientX, e.touches[0].clientY);
      }
    },
    { passive: true }
  );
  window.addEventListener(
    "touchmove",
    (e) => {
      if (e.touches && e.touches[0]) {
        setPointer(e.touches[0].clientX, e.touches[0].clientY);
      }
    },
    { passive: true }
  );
  window.addEventListener("touchend", clearPointer, { passive: true });
  window.addEventListener("touchcancel", clearPointer, { passive: true });
  window.addEventListener("blur", clearPointer, { passive: true });
  document.addEventListener("mouseleave", clearPointer, { passive: true });

  function handleResize() {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false);
  }
  window.addEventListener("resize", handleResize, { passive: true });

  const startTime = performance.now();

  function animate(now) {
    if (document.hidden) {
      rafId = null;
      return;
    }

    const elapsed = (now - startTime) * 0.001;

    // Smooth camera parallax lerp
    camera.position.x += (targetCamX - camera.position.x) * 0.05;
    camera.position.y += (targetCamY - camera.position.y) * 0.05;
    camera.lookAt(0, 0, 0);

    for (let i = 0; i < prisms.length; i += 1) {
      const p = prisms[i];
      p.group.position.x = p.baseX + Math.cos(elapsed * p.floatSpeed * 0.7 + p.phase) * 0.14;
      p.group.position.y = p.baseY + Math.sin(elapsed * p.floatSpeed + p.phase) * p.floatAmp;

      // Subtle proximity rotation acceleration when pointer is near this prism
      let targetBoost = 0;
      if (pointerActive) {
        tempVec.copy(p.group.position).project(camera);
        const dx = tempVec.x - pointerNDCX;
        const dy = tempVec.y - pointerNDCY;
        const dist = Math.hypot(dx, dy);
        if (dist < 0.55) {
          targetBoost = (1 - dist / 0.55) * 2.4;
        }
      }
      p.boost += (targetBoost - p.boost) * 0.08;

      const mult = 1 + p.boost;
      p.group.rotation.x += p.baseRotX * mult;
      p.group.rotation.y += p.baseRotY * mult;
    }

    renderer.render(scene, camera);
    rafId = requestAnimationFrame(animate);
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    } else if (!document.hidden && rafId === null) {
      rafId = requestAnimationFrame(animate);
    }
  });

  rafId = requestAnimationFrame(animate);
})();
