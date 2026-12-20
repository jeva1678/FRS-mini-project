/**
 * FRS — 3D Magnetic Elastic Hexagonal (Honeycomb) Lattice Background
 *
 * Pattern & Idle State:
 *   Clean, flat, evenly spaced flat-top hexagonal honeycomb vector mesh with
 *   subtle intersection dots in faint slate-blue (rgba(148, 163, 184, 0.18))
 *   over the white background. Stops rAF completely when settled/untouched.
 *
 * 3D Magnetic Warp (Mouse & Touch):
 *   Within ~180px of the pointer, vertices and edge midpoints are pulled
 *   toward the cursor with 3D perspective gravity-well depth so edges curve
 *   and stretch elastically without folding. Warped lines and dots smoothly
 *   transition into vibrant deep blue (#1d4ed8 / #1e3a8a) with softly glowing
 *   enlarged dots at the closest intersections.
 *
 * Smooth Elastic Snap-Back:
 *   Damped spring physics ease vertices and curved edge midpoints back to
 *   their flat resting coordinates while fading color back to faint slate-blue.
 */
(function () {
  if (typeof window === "undefined") return;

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

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  // Interactive 3D magnetic warp is strictly enabled on the starting Landing Page (/).
  // All other pages (Teacher Login, Teacher Dashboard, etc.) render a static light pattern
  // with zero pointer/touch listeners and zero requestAnimationFrame loops.
  const currentPath = window.location ? window.location.pathname : "";
  const isLandingPage =
    (currentPath === "/" || currentPath === "/index.html") &&
    canvas.getAttribute("data-interactive") !== "false";

  // Honeycomb geometry (flat-top hexagons)
  const HEX_SIDE = 30;
  const SQRT3 = Math.sqrt(3);
  const HEX_DX = 1.5 * HEX_SIDE; // 45px horizontal spacing between centers
  const HEX_DY = SQRT3 * HEX_SIDE; // ~51.96px vertical spacing between centers
  const MESH_MARGIN = HEX_SIDE * 3; // Extra bleed past viewport so warped edges stay anchored

  // 3D magnetic gravity-well parameters
  const WARP_RADIUS = 180;
  const WARP_RADIUS_SQ = WARP_RADIUS * WARP_RADIUS;
  const FOCAL_LENGTH = 380; // Virtual camera height for 3D perspective depth
  const WELL_DEPTH = 135; // Max Z depth of the gravity well at pointer center
  const MAG_PULL = 0.22; // Additional elastic radial pull toward pointer

  // Spring-damper physics (subtle elastic snap-back, zeta ~= 0.80)
  const SPRING_K = 175;
  const DAMPING = 21;
  const ENERGY_RISE_RATE = 14;
  const ENERGY_DECAY_RATE = 4.6;

  // Idle & active palette
  const IDLE_R = 148;
  const IDLE_G = 163;
  const IDLE_B = 184;
  const IDLE_LINE_ALPHA = 0.18;
  const IDLE_DOT_ALPHA = 0.24;
  const IDLE_DOT_RADIUS = 1.4;

  // Vibrant deep blue (#1d4ed8 -> #1e3a8a)
  const MID_R = 29;
  const MID_G = 78;
  const MID_B = 216;
  const DEEP_R = 30;
  const DEEP_G = 58;
  const DEEP_B = 138;

  const prefersReducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let width = window.innerWidth;
  let height = window.innerHeight;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

  // Vertex state (typed arrays for zero-GC 60 FPS updates)
  let vCount = 0;
  let vRestX = new Float32Array(0);
  let vRestY = new Float32Array(0);
  let vX = new Float32Array(0);
  let vY = new Float32Array(0);
  let vVX = new Float32Array(0);
  let vVY = new Float32Array(0);
  let vEnergy = new Float32Array(0);
  let vDepth = new Float32Array(0);

  // Edge state (including spring-damped midpoint for smooth elastic curving)
  let eCount = 0;
  let eA = new Int32Array(0);
  let eB = new Int32Array(0);
  let eRestMX = new Float32Array(0);
  let eRestMY = new Float32Array(0);
  let eMX = new Float32Array(0);
  let eMY = new Float32Array(0);
  let eMVX = new Float32Array(0);
  let eMVY = new Float32Array(0);

  let pointerActive = false;
  let pointerX = -9999;
  let pointerY = -9999;
  let rafId = null;
  let lastTime = 0;

  function buildMesh() {
    const vertMap = new Map();
    const edgeSet = new Set();

    const rxs = [];
    const rys = [];
    const eas = [];
    const ebs = [];

    function getOrCreateVertex(x, y) {
      const key = `${Math.round(x * 10)},${Math.round(y * 10)}`;
      let idx = vertMap.get(key);
      if (idx === undefined) {
        idx = rxs.length;
        vertMap.set(key, idx);
        rxs.push(x);
        rys.push(y);
      }
      return idx;
    }

    const colStart = Math.floor(-MESH_MARGIN / HEX_DX);
    const colEnd = Math.ceil((width + MESH_MARGIN) / HEX_DX);
    const rowStart = Math.floor(-MESH_MARGIN / HEX_DY);
    const rowEnd = Math.ceil((height + MESH_MARGIN) / HEX_DY);

    // Precompute unit hexagon vertex offsets (flat-top orientation)
    const cornerDX = new Float64Array(6);
    const cornerDY = new Float64Array(6);
    for (let i = 0; i < 6; i += 1) {
      const angle = (Math.PI / 3) * i;
      cornerDX[i] = Math.cos(angle) * HEX_SIDE;
      cornerDY[i] = Math.sin(angle) * HEX_SIDE;
    }

    for (let col = colStart; col <= colEnd; col += 1) {
      const cx = col * HEX_DX;
      const yOffset = (col & 1) !== 0 ? HEX_DY * 0.5 : 0;

      for (let row = rowStart; row <= rowEnd; row += 1) {
        const cy = row * HEX_DY + yOffset;
        const corners = new Int32Array(6);

        for (let i = 0; i < 6; i += 1) {
          corners[i] = getOrCreateVertex(cx + cornerDX[i], cy + cornerDY[i]);
        }

        for (let i = 0; i < 6; i += 1) {
          const u = corners[i];
          const v = corners[(i + 1) % 6];
          const lo = u < v ? u : v;
          const hi = u < v ? v : u;
          const eKey = lo * 131072 + hi;
          if (!edgeSet.has(eKey)) {
            edgeSet.add(eKey);
            eas.push(lo);
            ebs.push(hi);
          }
        }
      }
    }

    vCount = rxs.length;
    vRestX = Float32Array.from(rxs);
    vRestY = Float32Array.from(rys);
    vX = Float32Array.from(rxs);
    vY = Float32Array.from(rys);
    vVX = new Float32Array(vCount);
    vVY = new Float32Array(vCount);
    vEnergy = new Float32Array(vCount);
    vDepth = new Float32Array(vCount);

    eCount = eas.length;
    eA = Int32Array.from(eas);
    eB = Int32Array.from(ebs);
    eRestMX = new Float32Array(eCount);
    eRestMY = new Float32Array(eCount);
    eMX = new Float32Array(eCount);
    eMY = new Float32Array(eCount);
    eMVX = new Float32Array(eCount);
    eMVY = new Float32Array(eCount);

    for (let i = 0; i < eCount; i += 1) {
      const a = eA[i];
      const b = eB[i];
      const mx = (vRestX[a] + vRestX[b]) * 0.5;
      const my = (vRestY[a] + vRestY[b]) * 0.5;
      eRestMX[i] = mx;
      eRestMY[i] = my;
      eMX[i] = mx;
      eMY[i] = my;
    }
  }

  function resizeCanvas() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    buildMesh();
    renderFrame();
  }

  function wakeLoop() {
    if (!isLandingPage) return;
    if (rafId === null && !document.hidden) {
      lastTime = performance.now();
      rafId = requestAnimationFrame(loop);
    }
  }

  function setPointer(x, y) {
    if (!isLandingPage) return;
    pointerX = x;
    pointerY = y;
    pointerActive = true;
    wakeLoop();
  }

  function clearPointer() {
    if (!isLandingPage) return;
    pointerActive = false;
    wakeLoop();
  }

  if (isLandingPage) {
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
  }

  function colorForEnergy(e, baseAlpha, maxAlpha) {
    const t = e < 0 ? 0 : e > 1 ? 1 : e;
    let r;
    let g;
    let b;

    if (t <= 0.65) {
      const k = t / 0.65;
      r = Math.round(IDLE_R + (MID_R - IDLE_R) * k);
      g = Math.round(IDLE_G + (MID_G - IDLE_G) * k);
      b = Math.round(IDLE_B + (MID_B - IDLE_B) * k);
    } else {
      const k = (t - 0.65) / 0.35;
      r = Math.round(MID_R + (DEEP_R - MID_R) * k);
      g = Math.round(MID_G + (DEEP_G - MID_G) * k);
      b = Math.round(MID_B + (DEEP_B - MID_B) * k);
    }

    const alpha = baseAlpha + (maxAlpha - baseAlpha) * t;
    return `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
  }

  /**
   * Computes warped 2D projection and gravity-well intensity for a resting point.
   * Uses a strictly monotonic radial profile so lines never fold over themselves.
   */
  function computeWarpTarget(rx, ry) {
    const dx = rx - pointerX;
    const dy = ry - pointerY;
    const distSq = dx * dx + dy * dy;

    if (distSq >= WARP_RADIUS_SQ) {
      return null;
    }

    const uSq = distSq / WARP_RADIUS_SQ;
    const oneMinusUSq = 1 - uSq;
    const falloff = oneMinusUSq * oneMinusUSq; // Smooth zero-slope boundary at WARP_RADIUS

    if (prefersReducedMotion) {
      return {
        tx: rx,
        ty: ry,
        tEnergy: Math.pow(falloff, 0.72),
        tDepth: falloff * 0.5,
      };
    }

    // 3D perspective gravity well foreshortening + elastic magnetic pull
    const z = WELL_DEPTH * falloff;
    const perspScale = FOCAL_LENGTH / (FOCAL_LENGTH + z);
    const radialScale = perspScale * (1 - MAG_PULL * falloff);

    return {
      tx: pointerX + dx * radialScale,
      ty: pointerY + dy * radialScale,
      tEnergy: Math.pow(falloff, 0.68),
      tDepth: falloff,
    };
  }

  function stepSimulation(dt) {
    let anyMoving = false;
    const dampFactor = DAMPING * dt;
    const riseBlend = 1 - Math.exp(-ENERGY_RISE_RATE * dt);
    const decayBlend = 1 - Math.exp(-ENERGY_DECAY_RATE * dt);

    // Update vertices
    for (let i = 0; i < vCount; i += 1) {
      const rx = vRestX[i];
      const ry = vRestY[i];

      let tx = rx;
      let ty = ry;
      let tEnergy = 0;
      let tDepth = 0;

      if (pointerActive) {
        const dx = rx - pointerX;
        const dy = ry - pointerY;
        const distSq = dx * dx + dy * dy;
        if (distSq < WARP_RADIUS_SQ) {
          const uSq = distSq / WARP_RADIUS_SQ;
          const om = 1 - uSq;
          const falloff = om * om;
          tEnergy = Math.pow(falloff, 0.68);
          tDepth = prefersReducedMotion ? falloff * 0.5 : falloff;

          if (!prefersReducedMotion) {
            const z = WELL_DEPTH * falloff;
            const perspScale = FOCAL_LENGTH / (FOCAL_LENGTH + z);
            const radialScale = perspScale * (1 - MAG_PULL * falloff);
            tx = pointerX + dx * radialScale;
            ty = pointerY + dy * radialScale;
          }
        }
      }

      const x = vX[i];
      const y = vY[i];
      let vx = vVX[i];
      let vy = vVY[i];

      const errX = tx - x;
      const errY = ty - y;

      if (
        Math.abs(errX) > 0.02 ||
        Math.abs(errY) > 0.02 ||
        Math.abs(vx) > 0.05 ||
        Math.abs(vy) > 0.05
      ) {
        vx += errX * SPRING_K * dt;
        vy += errY * SPRING_K * dt;
        const dScale = Math.max(0, 1 - dampFactor);
        vx *= dScale;
        vy *= dScale;

        vX[i] = x + vx * dt;
        vY[i] = y + vy * dt;
        vVX[i] = vx;
        vVY[i] = vy;
        anyMoving = true;
      } else {
        vX[i] = tx;
        vY[i] = ty;
        vVX[i] = 0;
        vVY[i] = 0;
      }

      const prevE = vEnergy[i];
      const eBlend = tEnergy > prevE ? riseBlend : decayBlend;
      const nextE = prevE + (tEnergy - prevE) * eBlend;
      if (Math.abs(nextE) < 0.002 && tEnergy === 0) {
        vEnergy[i] = 0;
      } else {
        vEnergy[i] = nextE;
        if (Math.abs(tEnergy - nextE) > 0.002 || nextE > 0.002) {
          anyMoving = true;
        }
      }

      const prevD = vDepth[i];
      const dBlend = tDepth > prevD ? riseBlend : decayBlend;
      const nextD = prevD + (tDepth - prevD) * dBlend;
      if (Math.abs(nextD) < 0.002 && tDepth === 0) {
        vDepth[i] = 0;
      } else {
        vDepth[i] = nextD;
      }
    }

    // Update edge midpoints so lines smoothly bow & snap back as quadratic curves
    if (!prefersReducedMotion) {
      for (let i = 0; i < eCount; i += 1) {
        const rmx = eRestMX[i];
        const rmy = eRestMY[i];

        let tmx = rmx;
        let tmy = rmy;

        if (pointerActive) {
          const warp = computeWarpTarget(rmx, rmy);
          if (warp) {
            tmx = warp.tx;
            tmy = warp.ty;
          }
        }

        const mx = eMX[i];
        const my = eMY[i];
        let mvx = eMVX[i];
        let mvy = eMVY[i];
        const errX = tmx - mx;
        const errY = tmy - my;

        if (
          Math.abs(errX) > 0.02 ||
          Math.abs(errY) > 0.02 ||
          Math.abs(mvx) > 0.05 ||
          Math.abs(mvy) > 0.05
        ) {
          mvx += errX * SPRING_K * dt;
          mvy += errY * SPRING_K * dt;
          const dScale = Math.max(0, 1 - dampFactor);
          mvx *= dScale;
          mvy *= dScale;

          eMX[i] = mx + mvx * dt;
          eMY[i] = my + mvy * dt;
          eMVX[i] = mvx;
          eMVY[i] = mvy;
          anyMoving = true;
        } else {
          eMX[i] = tmx;
          eMY[i] = tmy;
          eMVX[i] = 0;
          eMVY[i] = 0;
        }
      }
    }

    return anyMoving;
  }

  function renderFrame() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const activeEdges = [];

    // 1. Batch-stroke all flat untouched hexagonal edges in one single draw call
    ctx.strokeStyle = `rgba(${IDLE_R},${IDLE_G},${IDLE_B},${IDLE_LINE_ALPHA})`;
    ctx.lineWidth = 1;
    ctx.lineCap = "round";
    ctx.beginPath();

    for (let i = 0; i < eCount; i += 1) {
      const a = eA[i];
      const b = eB[i];
      const eMax = vEnergy[a] > vEnergy[b] ? vEnergy[a] : vEnergy[b];
      const moved =
        Math.abs(vX[a] - vRestX[a]) > 0.06 ||
        Math.abs(vY[a] - vRestY[a]) > 0.06 ||
        Math.abs(vX[b] - vRestX[b]) > 0.06 ||
        Math.abs(vY[b] - vRestY[b]) > 0.06 ||
        (!prefersReducedMotion &&
          (Math.abs(eMX[i] - eRestMX[i]) > 0.06 || Math.abs(eMY[i] - eRestMY[i]) > 0.06));

      if (eMax > 0.015 || moved) {
        activeEdges.push(i);
      } else {
        ctx.moveTo(vRestX[a], vRestY[a]);
        ctx.lineTo(vRestX[b], vRestY[b]);
      }
    }
    ctx.stroke();

    // 2. Draw warped & glowing curved edges individually for smooth 3D elastic depth
    for (let k = 0; k < activeEdges.length; k += 1) {
      const i = activeEdges[k];
      const a = eA[i];
      const b = eB[i];
      const ax = vX[a];
      const ay = vY[a];
      const bx = vX[b];
      const by = vY[b];

      const eAvg = (vEnergy[a] + vEnergy[b]) * 0.5;
      const ePeak = vEnergy[a] > vEnergy[b] ? vEnergy[a] : vEnergy[b];
      const energy = eAvg * 0.65 + ePeak * 0.35;

      ctx.strokeStyle = colorForEnergy(energy, IDLE_LINE_ALPHA, 0.86);
      ctx.lineWidth = 1 + energy * 0.78;
      ctx.beginPath();
      ctx.moveTo(ax, ay);

      if (prefersReducedMotion) {
        ctx.lineTo(bx, by);
      } else {
        // Quadratic Bézier passing exactly through the spring-warped midpoint
        const cx = 2 * eMX[i] - 0.5 * (ax + bx);
        const cy = 2 * eMY[i] - 0.5 * (ay + by);
        ctx.quadraticCurveTo(cx, cy, bx, by);
      }
      ctx.stroke();
    }

    // 3. Batch-draw flat resting intersection dots
    const activeDots = [];
    ctx.fillStyle = `rgba(${IDLE_R},${IDLE_G},${IDLE_B},${IDLE_DOT_ALPHA})`;
    ctx.beginPath();

    for (let i = 0; i < vCount; i += 1) {
      const rx = vRestX[i];
      const ry = vRestY[i];
      if (rx < -12 || rx > width + 12 || ry < -12 || ry > height + 12) continue;

      if (
        vEnergy[i] > 0.015 ||
        Math.abs(vX[i] - rx) > 0.06 ||
        Math.abs(vY[i] - ry) > 0.06
      ) {
        activeDots.push(i);
      } else {
        ctx.moveTo(rx + IDLE_DOT_RADIUS, ry);
        ctx.arc(rx, ry, IDLE_DOT_RADIUS, 0, Math.PI * 2);
      }
    }
    ctx.fill();

    // 4. Draw warped glowing dots at closest intersections
    for (let k = 0; k < activeDots.length; k += 1) {
      const i = activeDots[k];
      const x = vX[i];
      const y = vY[i];
      const e = vEnergy[i];
      const depth = vDepth[i];
      const radius = IDLE_DOT_RADIUS + depth * 1.9;

      // Soft outer halo for closest glowing dots
      if (e > 0.22) {
        const haloStrength = (e - 0.22) / 0.78;
        const haloR = radius * (2.2 + haloStrength * 0.9);
        ctx.fillStyle = `rgba(29,78,216,${(0.2 * haloStrength).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(x, y, haloR, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = colorForEnergy(e, IDLE_DOT_ALPHA, 0.96);
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function loop(now) {
    rafId = null;
    if (document.hidden) return;

    const dt = Math.min(0.033, Math.max(0.004, (now - lastTime) / 1000));
    lastTime = now;

    const stillMoving = stepSimulation(dt);
    renderFrame();

    if (stillMoving) {
      rafId = requestAnimationFrame(loop);
    }
  }

  window.addEventListener("resize", resizeCanvas, { passive: true });
  if (isLandingPage) {
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      } else if (!document.hidden && pointerActive) {
        wakeLoop();
      }
    });
  }

  resizeCanvas();
})();
