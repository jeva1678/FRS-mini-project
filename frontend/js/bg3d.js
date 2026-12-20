/**
 * FRS — Interactive 3D Hexagonal Matrix Grid Background
 *
 * Strict Idle Rule:
 *   Remains completely calm, neutral, and still until pointerdown / click /
 *   touchstart / drag. On touch or click, tiles under the pointer illuminate
 *   in electric cyan, indigo, and neon emerald, elevate in 3D, and emit an
 *   expanding luminous ripple before smoothly easing back to normal over ~800ms.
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
    45,
    window.innerWidth / Math.max(1, window.innerHeight),
    0.1,
    100
  );
  camera.position.set(0, 0, 18);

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

  const gridGroup = new THREE.Group();
  scene.add(gridGroup);

  const HEX_RADIUS = 0.72;
  const hexGeo = new THREE.CircleGeometry(HEX_RADIUS * 0.92, 6);
  const innerGeo = new THREE.CircleGeometry(HEX_RADIUS * 0.54, 6);
  const edgeGeo = new THREE.EdgesGeometry(hexGeo);

  const BASE_FILL = new THREE.Color(0xcbd5e1);
  const BASE_EDGE = new THREE.Color(0x94a3b8);
  const ACCENT_PALETTE = [
    new THREE.Color(0x22d3ee), // Electric Cyan
    new THREE.Color(0x4f46e5), // Indigo
    new THREE.Color(0x06b6d4), // Bright Cyan
  ];

  const tiles = [];
  const cols = 20;
  const rows = 14;
  const dx = HEX_RADIUS * 1.78;
  const dy = HEX_RADIUS * 1.54;

  let tileIndex = 0;
  for (let r = -Math.floor(rows / 2); r <= Math.floor(rows / 2); r += 1) {
    for (let c = -Math.floor(cols / 2); c <= Math.floor(cols / 2); c += 1) {
      const xOffset = (r % 2) * (dx * 0.5);
      const x = c * dx + xOffset;
      const y = r * dy;

      const accent = ACCENT_PALETTE[tileIndex % ACCENT_PALETTE.length];
      tileIndex += 1;

      const fillMat = new THREE.MeshBasicMaterial({
        color: BASE_FILL.clone(),
        transparent: true,
        opacity: 0.08,
        depthWrite: false,
      });
      const fillMesh = new THREE.Mesh(hexGeo, fillMat);

      const innerMat = new THREE.MeshBasicMaterial({
        color: accent.clone(),
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const innerMesh = new THREE.Mesh(innerGeo, innerMat);
      innerMesh.position.z = 0.02;

      const lineMat = new THREE.LineBasicMaterial({
        color: BASE_EDGE.clone(),
        transparent: true,
        opacity: 0.22,
        depthWrite: false,
      });
      const edgeMesh = new THREE.LineSegments(edgeGeo, lineMat);
      edgeMesh.position.z = 0.03;

      const tileGroup = new THREE.Group();
      tileGroup.position.set(x, y, 0);
      tileGroup.add(fillMesh);
      tileGroup.add(innerMesh);
      tileGroup.add(edgeMesh);
      gridGroup.add(tileGroup);

      tiles.push({
        group: tileGroup,
        fillMat,
        innerMat,
        lineMat,
        accent,
        baseX: x,
        baseY: y,
        energy: 0,
      });
    }
  }

  const FX_STORAGE_KEY = "frs_bg3d_enabled";
  let fxEnabled = true;
  try {
    const stored = localStorage.getItem(FX_STORAGE_KEY);
    if (stored === "0" || stored === "false") fxEnabled = false;
  } catch (_) {}

  const ripples = [];
  let pointerDown = false;
  let pointerWX = 0;
  let pointerWY = 0;
  let pointerActive = false;
  let rafId = null;
  let lastFrameTime = 0;

  function screenToWorld(clientX, clientY) {
    const nx = (clientX / Math.max(1, window.innerWidth)) * 2 - 1;
    const ny = -(clientY / Math.max(1, window.innerHeight)) * 2 + 1;
    const vFov = (camera.fov * Math.PI) / 180;
    const h = 2 * Math.tan(vFov / 2) * camera.position.z;
    const w = h * camera.aspect;
    return { wx: (nx * w) / 2, wy: (ny * h) / 2 };
  }

  function triggerInteraction(clientX, clientY, spawnWave = true) {
    if (!fxEnabled || document.hidden) return;
    const pt = screenToWorld(clientX, clientY);
    pointerWX = pt.wx;
    pointerWY = pt.wy;
    pointerActive = true;
    if (spawnWave) {
      ripples.push({ x: pt.wx, y: pt.wy, radius: 0.15, maxRadius: 14, strength: 1.0 });
      if (ripples.length > 5) ripples.shift();
    }
    ensureAnimating();
  }

  window.addEventListener(
    "pointerdown",
    (e) => {
      pointerDown = true;
      triggerInteraction(e.clientX, e.clientY, true);
    },
    { passive: true }
  );
  window.addEventListener(
    "pointermove",
    (e) => {
      if (!pointerDown) return;
      triggerInteraction(e.clientX, e.clientY, false);
    },
    { passive: true }
  );
  window.addEventListener(
    "pointerup",
    () => {
      pointerDown = false;
      pointerActive = false;
    },
    { passive: true }
  );
  window.addEventListener(
    "pointercancel",
    () => {
      pointerDown = false;
      pointerActive = false;
    },
    { passive: true }
  );
  window.addEventListener(
    "click",
    (e) => {
      if (e.clientX || e.clientY) {
        triggerInteraction(e.clientX, e.clientY, true);
        pointerActive = false;
      }
    },
    { passive: true }
  );
  window.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches && e.touches[0]) {
        pointerDown = true;
        triggerInteraction(e.touches[0].clientX, e.touches[0].clientY, true);
      }
    },
    { passive: true }
  );
  window.addEventListener(
    "touchmove",
    (e) => {
      if (e.touches && e.touches[0]) {
        triggerInteraction(e.touches[0].clientX, e.touches[0].clientY, false);
      }
    },
    { passive: true }
  );
  window.addEventListener(
    "touchend",
    () => {
      pointerDown = false;
      pointerActive = false;
    },
    { passive: true }
  );

  function renderOnce() {
    if (!fxEnabled) return;
    renderer.render(scene, camera);
  }

  function ensureAnimating() {
    if (!fxEnabled || document.hidden) return;
    if (rafId === null) {
      lastFrameTime = performance.now();
      rafId = requestAnimationFrame(animate);
    }
  }

  function animate(now) {
    rafId = null;
    if (!fxEnabled || document.hidden) return;

    const dt = Math.min(0.05, Math.max(0.004, (now - lastFrameTime) / 1000));
    lastFrameTime = now;

    // Advance luminous ripples
    for (let r = ripples.length - 1; r >= 0; r -= 1) {
      ripples[r].radius += dt * 15.5;
      ripples[r].strength *= Math.exp(-dt / 0.34);
      if (ripples[r].radius > ripples[r].maxRadius || ripples[r].strength < 0.015) {
        ripples.splice(r, 1);
      }
    }

    // ~600ms smooth return to normal after release (e^(-0.60 / 0.13) ~= 0.0099)
    const decay = Math.exp(-dt / 0.13);
    let anyActive = ripples.length > 0 || pointerActive;

    for (let i = 0; i < tiles.length; i += 1) {
      const t = tiles[i];
      let targetEnergy = 0;

      if (pointerActive) {
        const dist = Math.hypot(t.baseX - pointerWX, t.baseY - pointerWY);
        if (dist < 2.8) {
          targetEnergy = Math.max(targetEnergy, Math.pow(1 - dist / 2.8, 0.75));
        }
      }

      for (let r = 0; r < ripples.length; r += 1) {
        const rip = ripples[r];
        const dist = Math.hypot(t.baseX - rip.x, t.baseY - rip.y);
        const band = Math.abs(dist - rip.radius);
        if (band < 1.7) {
          const wave = Math.cos((band / 1.7) * (Math.PI / 2)) * rip.strength;
          targetEnergy = Math.max(targetEnergy, wave * 0.95);
        }
      }

      if (targetEnergy > t.energy) {
        // Immediate bright illumination on touch/click
        t.energy += (targetEnergy - t.energy) * 0.55;
      } else {
        // Smooth ~800ms ease back to rest
        t.energy *= decay;
      }

      if (t.energy < 0.005 && targetEnergy === 0) {
        t.energy = 0;
      } else if (t.energy > 0) {
        anyActive = true;
      }

      const e = t.energy;
      t.group.position.z = e * 2.1;
      t.group.rotation.x = e * 0.36;
      t.group.rotation.y = e * 0.36;

      t.fillMat.color.copy(BASE_FILL).lerp(t.accent, Math.min(1, e * 1.15));
      t.fillMat.opacity = 0.08 + e * 0.48;

      t.innerMat.color.copy(t.accent);
      t.innerMat.opacity = e * 0.62;

      t.lineMat.color.copy(BASE_EDGE).lerp(t.accent, Math.min(1, e * 1.25));
      t.lineMat.opacity = 0.22 + e * 0.76;
    }

    renderer.render(scene, camera);

    if (anyActive) {
      rafId = requestAnimationFrame(animate);
    }
  }

  function syncToggleButtons() {
    document.querySelectorAll("[data-toggle-3d-fx]").forEach((btn) => {
      btn.textContent = fxEnabled ? "3D FX: On" : "3D FX: Off";
      btn.setAttribute("aria-pressed", fxEnabled ? "true" : "false");
      btn.className = fxEnabled
        ? "inline-flex items-center gap-1.5 rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1 text-xs font-semibold text-indigo-700 transition hover:bg-indigo-100"
        : "inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600 transition hover:bg-slate-200";
    });
  }

  function applyFxState() {
    canvas.style.display = fxEnabled ? "block" : "none";
    if (!fxEnabled && rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    } else if (fxEnabled) {
      renderOnce();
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
    if (btn) toggleBg3d();
  });

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / Math.max(1, window.innerHeight);
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderOnce();
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    } else if (!document.hidden && fxEnabled) {
      renderOnce();
    }
  });

  applyFxState();
})();
