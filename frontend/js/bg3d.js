/**
 * FRS — Calm 3D Hexagonal / Geometric Matrix Grid Background
 *
 * Strict Idle Rule:
 *   When the user is not touching, clicking, or dragging, the grid remains
 *   completely calm, neutral, and still (zero animation frames).
 *   On click, tap, or drag, nearby hex tiles gently lift and propagate a
 *   subtle indigo-cyan ripple before settling back to rest.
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

  // Hexagonal lattice geometry
  const HEX_RADIUS = 0.72;
  const hexGeo = new THREE.CircleGeometry(HEX_RADIUS * 0.92, 6);
  const edgeGeo = new THREE.EdgesGeometry(hexGeo);

  const BASE_FILL = new THREE.Color(0xcbd5e1); // Soft neutral slate
  const BASE_EDGE = new THREE.Color(0x94a3b8);
  const ACTIVE_COLOR = new THREE.Color(0x4f46e5); // Indigo accent on interaction

  const tiles = [];
  const cols = 20;
  const rows = 14;
  const dx = HEX_RADIUS * 1.78;
  const dy = HEX_RADIUS * 1.54;

  for (let r = -Math.floor(rows / 2); r <= Math.floor(rows / 2); r += 1) {
    for (let c = -Math.floor(cols / 2); c <= Math.floor(cols / 2); c += 1) {
      const xOffset = (r % 2) * (dx * 0.5);
      const x = c * dx + xOffset;
      const y = r * dy;

      const fillMat = new THREE.MeshBasicMaterial({
        color: BASE_FILL.clone(),
        transparent: true,
        opacity: 0.08,
        depthWrite: false,
      });
      const fillMesh = new THREE.Mesh(hexGeo, fillMat);

      const lineMat = new THREE.LineBasicMaterial({
        color: BASE_EDGE.clone(),
        transparent: true,
        opacity: 0.22,
        depthWrite: false,
      });
      const edgeMesh = new THREE.LineSegments(edgeGeo, lineMat);

      const tileGroup = new THREE.Group();
      tileGroup.position.set(x, y, 0);
      tileGroup.add(fillMesh);
      tileGroup.add(edgeMesh);
      gridGroup.add(tileGroup);

      tiles.push({
        group: tileGroup,
        fillMat,
        lineMat,
        baseX: x,
        baseY: y,
        z: 0,
        energy: 0,
      });
    }
  }

  // 3D FX On/Off toggle state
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

  function screenToWorld(clientX, clientY) {
    const nx = (clientX / Math.max(1, window.innerWidth)) * 2 - 1;
    const ny = -(clientY / Math.max(1, window.innerHeight)) * 2 + 1;
    const vFov = (camera.fov * Math.PI) / 180;
    const h = 2 * Math.tan(vFov / 2) * camera.position.z;
    const w = h * camera.aspect;
    return { wx: (nx * w) / 2, wy: (ny * h) / 2 };
  }

  function triggerRipple(clientX, clientY) {
    if (!fxEnabled || document.hidden) return;
    const pt = screenToWorld(clientX, clientY);
    pointerWX = pt.wx;
    pointerWY = pt.wy;
    pointerActive = true;
    ripples.push({ x: pt.wx, y: pt.wy, radius: 0.2, maxRadius: 15, strength: 1.0 });
    if (ripples.length > 5) ripples.shift();
    ensureAnimating();
  }

  window.addEventListener(
    "mousedown",
    (e) => {
      pointerDown = true;
      triggerRipple(e.clientX, e.clientY);
    },
    { passive: true }
  );
  window.addEventListener(
    "mouseup",
    () => {
      pointerDown = false;
      pointerActive = false;
    },
    { passive: true }
  );
  window.addEventListener(
    "mousemove",
    (e) => {
      if (!pointerDown || !fxEnabled || document.hidden) return;
      const pt = screenToWorld(e.clientX, e.clientY);
      pointerWX = pt.wx;
      pointerWY = pt.wy;
      pointerActive = true;
      ensureAnimating();
    },
    { passive: true }
  );
  window.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches && e.touches[0]) {
        pointerDown = true;
        triggerRipple(e.touches[0].clientX, e.touches[0].clientY);
      }
    },
    { passive: true }
  );
  window.addEventListener(
    "touchmove",
    (e) => {
      if (!fxEnabled || document.hidden) return;
      if (e.touches && e.touches[0]) {
        const pt = screenToWorld(e.touches[0].clientX, e.touches[0].clientY);
        pointerWX = pt.wx;
        pointerWY = pt.wy;
        pointerActive = true;
        ensureAnimating();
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
      rafId = requestAnimationFrame(animate);
    }
  }

  function animate() {
    rafId = null;
    if (!fxEnabled || document.hidden) return;

    for (let r = ripples.length - 1; r >= 0; r -= 1) {
      ripples[r].radius += 0.28;
      ripples[r].strength *= 0.94;
      if (ripples[r].radius > ripples[r].maxRadius || ripples[r].strength < 0.02) {
        ripples.splice(r, 1);
      }
    }

    let anyActive = ripples.length > 0 || pointerActive;

    for (let i = 0; i < tiles.length; i += 1) {
      const t = tiles[i];
      let targetEnergy = 0;

      if (pointerActive) {
        const dist = Math.hypot(t.baseX - pointerWX, t.baseY - pointerWY);
        if (dist < 2.6) {
          targetEnergy = Math.max(targetEnergy, (1 - dist / 2.6) * 0.9);
        }
      }

      for (let r = 0; r < ripples.length; r += 1) {
        const rip = ripples[r];
        const dist = Math.hypot(t.baseX - rip.x, t.baseY - rip.y);
        const band = Math.abs(dist - rip.radius);
        if (band < 1.4) {
          const wave = Math.cos((band / 1.4) * (Math.PI / 2)) * rip.strength;
          targetEnergy = Math.max(targetEnergy, wave);
        }
      }

      t.energy += (targetEnergy - t.energy) * 0.16;
      if (t.energy < 0.004 && targetEnergy === 0) {
        t.energy = 0;
      } else if (t.energy > 0) {
        anyActive = true;
      }

      t.group.position.z = t.energy * 0.9;
      t.group.rotation.x = t.energy * 0.18;
      t.group.rotation.y = t.energy * 0.18;

      t.fillMat.color.copy(BASE_FILL).lerp(ACTIVE_COLOR, t.energy * 0.75);
      t.fillMat.opacity = 0.08 + t.energy * 0.22;
      t.lineMat.color.copy(BASE_EDGE).lerp(ACTIVE_COLOR, t.energy * 0.85);
      t.lineMat.opacity = 0.22 + t.energy * 0.45;
    }

    renderer.render(scene, camera);

    // Strictly stop animation loop once all tiles return to normal idle state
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

  // Render initial calm static hexagonal grid
  applyFxState();
})();
