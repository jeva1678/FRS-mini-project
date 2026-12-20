/**
 * FRS — Interactive 3D Eigen-Mesh / Matrix Particle Network Background
 * Powered by Three.js (CDN) with mouse/touch parallax, particle interaction,
 * expanding click/tap ripple waves, and automatic visibility pausing.
 */
(function () {
  if (typeof window === "undefined" || typeof THREE === "undefined") return;

  let canvas = document.getElementById("bg-3d-canvas");
  if (!canvas) {
    canvas = document.createElement("canvas");
    canvas.id = "bg-3d-canvas";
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

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(
    55,
    window.innerWidth / Math.max(1, window.innerHeight),
    0.1,
    100
  );
  camera.position.z = 16;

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

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight);

  const rootGroup = new THREE.Group();
  scene.add(rootGroup);

  // Subtle wireframe icosahedron in background
  const wireGeo = new THREE.IcosahedronGeometry(7.2, 1);
  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x4f46e5,
    wireframe: true,
    transparent: true,
    opacity: 0.08,
  });
  const wireMesh = new THREE.Mesh(wireGeo, wireMat);
  rootGroup.add(wireMesh);

  // Soft circular glow sprite texture
  function createGlowTexture() {
    const c = document.createElement("canvas");
    c.width = 32;
    c.height = 32;
    const ctx = c.getContext("2d");
    const grad = ctx.createRadialGradient(16, 16, 1, 16, 16, 16);
    grad.addColorStop(0, "rgba(255,255,255,1)");
    grad.addColorStop(0.35, "rgba(255,255,255,0.7)");
    grad.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 32, 32);
    const tex = new THREE.CanvasTexture(c);
    return tex;
  }

  const NODE_COUNT = 68;
  const MAX_DIST = 4.2;
  const MAX_DIST_SQ = MAX_DIST * MAX_DIST;

  const positions = new Float32Array(NODE_COUNT * 3);
  const basePositions = new Float32Array(NODE_COUNT * 3);
  const velocities = new Float32Array(NODE_COUNT * 3);
  const colors = new Float32Array(NODE_COUNT * 3);

  const palette = [
    new THREE.Color(0x4f46e5), // Indigo
    new THREE.Color(0x2563eb), // Blue
    new THREE.Color(0x06b6d4), // Cyan
  ];

  for (let i = 0; i < NODE_COUNT; i += 1) {
    const ix = i * 3;
    const x = (Math.random() - 0.5) * 22;
    const y = (Math.random() - 0.5) * 14;
    const z = (Math.random() - 0.5) * 8;
    positions[ix] = x;
    positions[ix + 1] = y;
    positions[ix + 2] = z;
    basePositions[ix] = x;
    basePositions[ix + 1] = y;
    basePositions[ix + 2] = z;

    velocities[ix] = (Math.random() - 0.5) * 0.012;
    velocities[ix + 1] = (Math.random() - 0.5) * 0.012;
    velocities[ix + 2] = (Math.random() - 0.5) * 0.008;

    const c = palette[i % palette.length];
    colors[ix] = c.r;
    colors[ix + 1] = c.g;
    colors[ix + 2] = c.b;
  }

  const pointGeo = new THREE.BufferGeometry();
  pointGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  pointGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

  const pointMat = new THREE.PointsMaterial({
    size: 0.34,
    map: createGlowTexture(),
    vertexColors: true,
    transparent: true,
    opacity: 0.72,
    depthWrite: false,
  });
  const points = new THREE.Points(pointGeo, pointMat);
  rootGroup.add(points);

  // Pre-allocated line segments buffer (zero GC churn per frame)
  const maxLines = (NODE_COUNT * (NODE_COUNT - 1)) / 2;
  const linePositions = new Float32Array(maxLines * 6);
  const lineColors = new Float32Array(maxLines * 6);
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute("position", new THREE.BufferAttribute(linePositions, 3));
  lineGeo.setAttribute("color", new THREE.BufferAttribute(lineColors, 3));
  lineGeo.setDrawRange(0, 0);

  const lineMat = new THREE.LineBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.24,
    depthWrite: false,
  });
  const lines = new THREE.LineSegments(lineGeo, lineMat);
  rootGroup.add(lines);

  // Pointer & Ripple state
  const pointer = { nx: 0, ny: 0, wx: 0, wy: 0, active: false };
  const ripples = [];

  function screenToWorld(clientX, clientY) {
    const nx = (clientX / Math.max(1, window.innerWidth)) * 2 - 1;
    const ny = -(clientY / Math.max(1, window.innerHeight)) * 2 + 1;
    const vFov = (camera.fov * Math.PI) / 180;
    const h = 2 * Math.tan(vFov / 2) * camera.position.z;
    const w = h * camera.aspect;
    return { nx, ny, wx: (nx * w) / 2, wy: (ny * h) / 2 };
  }

  function updatePointer(clientX, clientY) {
    const pt = screenToWorld(clientX, clientY);
    pointer.nx = pt.nx;
    pointer.ny = pt.ny;
    pointer.wx = pt.wx;
    pointer.wy = pt.wy;
    pointer.active = true;
  }

  function spawnRipple(clientX, clientY) {
    const pt = screenToWorld(clientX, clientY);
    ripples.push({ x: pt.wx, y: pt.wy, radius: 0.2, maxRadius: 14, strength: 1.0 });
    if (ripples.length > 6) ripples.shift();
  }

  window.addEventListener("mousemove", (e) => updatePointer(e.clientX, e.clientY), { passive: true });
  window.addEventListener(
    "mousedown",
    (e) => {
      updatePointer(e.clientX, e.clientY);
      spawnRipple(e.clientX, e.clientY);
    },
    { passive: true }
  );
  window.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches && e.touches[0]) {
        updatePointer(e.touches[0].clientX, e.touches[0].clientY);
        spawnRipple(e.touches[0].clientX, e.touches[0].clientY);
      }
    },
    { passive: true }
  );
  window.addEventListener(
    "touchmove",
    (e) => {
      if (e.touches && e.touches[0]) {
        updatePointer(e.touches[0].clientX, e.touches[0].clientY);
      }
    },
    { passive: true }
  );

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / Math.max(1, window.innerHeight);
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  const FX_STORAGE_KEY = "frs_bg3d_enabled";
  let fxEnabled = true;
  try {
    const stored = localStorage.getItem(FX_STORAGE_KEY);
    if (stored === "0" || stored === "false") fxEnabled = false;
  } catch (_) {}

  let rafId = null;
  let paused = document.hidden || !fxEnabled;

  function syncToggleButtons() {
    document.querySelectorAll("[data-toggle-3d-fx]").forEach((btn) => {
      btn.textContent = fxEnabled ? "3D FX: On" : "3D FX: Off";
      btn.setAttribute("aria-pressed", fxEnabled ? "true" : "false");
      if (fxEnabled) {
        btn.className =
          "inline-flex items-center gap-1.5 rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700 transition hover:bg-indigo-100";
      } else {
        btn.className =
          "inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600 transition hover:bg-slate-200";
      }
    });
  }

  function applyFxState() {
    canvas.style.display = fxEnabled ? "block" : "none";
    paused = document.hidden || !fxEnabled;
    if (paused && rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    } else if (!paused && rafId === null) {
      animate();
    }
    syncToggleButtons();
  }

  function setBg3dEnabled(enabled) {
    fxEnabled = Boolean(enabled);
    try {
      localStorage.setItem(FX_STORAGE_KEY, fxEnabled ? "1" : "0");
    } catch (_) {}
    applyFxState();
  }

  function toggleBg3d() {
    setBg3dEnabled(!fxEnabled);
    return fxEnabled;
  }

  window.isBg3dEnabled = () => fxEnabled;
  window.setBg3dEnabled = setBg3dEnabled;
  window.toggleBg3d = toggleBg3d;

  document.addEventListener("click", (event) => {
    const btn = event.target.closest?.("[data-toggle-3d-fx]");
    if (btn) {
      toggleBg3d();
    }
  });

  function animate() {
    if (paused) {
      rafId = null;
      return;
    }
    rafId = requestAnimationFrame(animate);

    // Smooth 3D parallax tilt
    const targetRotY = pointer.nx * 0.18;
    const targetRotX = -pointer.ny * 0.14;
    rootGroup.rotation.y += (targetRotY - rootGroup.rotation.y) * 0.04;
    rootGroup.rotation.x += (targetRotX - rootGroup.rotation.x) * 0.04;

    wireMesh.rotation.y += 0.0018;
    wireMesh.rotation.x += 0.0009;

    // Advance expanding ripples
    for (let r = ripples.length - 1; r >= 0; r -= 1) {
      ripples[r].radius += 0.24;
      ripples[r].strength *= 0.955;
      if (ripples[r].radius > ripples[r].maxRadius || ripples[r].strength < 0.03) {
        ripples.splice(r, 1);
      }
    }

    // Update particle positions
    for (let i = 0; i < NODE_COUNT; i += 1) {
      const ix = i * 3;
      basePositions[ix] += velocities[ix];
      basePositions[ix + 1] += velocities[ix + 1];
      basePositions[ix + 2] += velocities[ix + 2];

      if (basePositions[ix] > 11 || basePositions[ix] < -11) velocities[ix] *= -1;
      if (basePositions[ix + 1] > 7 || basePositions[ix + 1] < -7) velocities[ix + 1] *= -1;
      if (basePositions[ix + 2] > 4 || basePositions[ix + 2] < -4) velocities[ix + 2] *= -1;

      let px = basePositions[ix];
      let py = basePositions[ix + 1];
      let pz = basePositions[ix + 2];

      // Mouse/touch gentle attraction + repel near center
      if (pointer.active) {
        const dx = pointer.wx - px;
        const dy = pointer.wy - py;
        const distSq = dx * dx + dy * dy;
        if (distSq < 18 && distSq > 0.01) {
          const dist = Math.sqrt(distSq);
          const factor = dist < 2.2 ? -0.35 * (1 - dist / 2.2) : 0.14 * (1 - dist / 4.25);
          px += (dx / dist) * factor;
          py += (dy / dist) * factor;
        }
      }

      // Apply expanding 3D ripple waves
      for (let r = 0; r < ripples.length; r += 1) {
        const rip = ripples[r];
        const rdx = px - rip.x;
        const rdy = py - rip.y;
        const rDist = Math.sqrt(rdx * rdx + rdy * rdy);
        const band = Math.abs(rDist - rip.radius);
        if (band < 1.6 && rDist > 0.001) {
          const wave = Math.cos((band / 1.6) * (Math.PI / 2)) * rip.strength;
          pz += wave * 1.45;
          px += (rdx / rDist) * wave * 0.45;
          py += (rdy / rDist) * wave * 0.45;
        }
      }

      positions[ix] = px;
      positions[ix + 1] = py;
      positions[ix + 2] = pz;
    }
    pointGeo.attributes.position.needsUpdate = true;

    // Rebuild connecting Eigen-Mesh lines
    let lineVertexIdx = 0;
    for (let i = 0; i < NODE_COUNT; i += 1) {
      const ix = i * 3;
      const x1 = positions[ix];
      const y1 = positions[ix + 1];
      const z1 = positions[ix + 2];

      for (let j = i + 1; j < NODE_COUNT; j += 1) {
        const jx = j * 3;
        const dx = x1 - positions[jx];
        const dy = y1 - positions[jx + 1];
        const dz = z1 - positions[jx + 2];
        const dSq = dx * dx + dy * dy + dz * dz;

        if (dSq < MAX_DIST_SQ) {
          linePositions[lineVertexIdx] = x1;
          linePositions[lineVertexIdx + 1] = y1;
          linePositions[lineVertexIdx + 2] = z1;
          linePositions[lineVertexIdx + 3] = positions[jx];
          linePositions[lineVertexIdx + 4] = positions[jx + 1];
          linePositions[lineVertexIdx + 5] = positions[jx + 2];

          lineColors[lineVertexIdx] = colors[ix];
          lineColors[lineVertexIdx + 1] = colors[ix + 1];
          lineColors[lineVertexIdx + 2] = colors[ix + 2];
          lineColors[lineVertexIdx + 3] = colors[jx];
          lineColors[lineVertexIdx + 4] = colors[jx + 1];
          lineColors[lineVertexIdx + 5] = colors[jx + 2];

          lineVertexIdx += 6;
        }
      }
    }

    lineGeo.attributes.position.needsUpdate = true;
    lineGeo.attributes.color.needsUpdate = true;
    lineGeo.setDrawRange(0, lineVertexIdx / 3);

    renderer.render(scene, camera);
  }

  document.addEventListener("visibilitychange", () => {
    paused = document.hidden || !fxEnabled;
    if (paused && rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    } else if (!paused && rafId === null) {
      animate();
    }
  });

  applyFxState();
})();
