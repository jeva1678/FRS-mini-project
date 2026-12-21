/**
 * FRS — Scattered Circles Background
 *
 * Pattern & Resting State:
 *   Clean, evenly distributed, randomly placed circles (radii 8px–28px) over
 *   the clean white background with thin faint slate-blue outlines
 *   (rgba(148, 163, 184, 0.22)) and a very soft, nearly transparent fill
 *   (rgba(148, 163, 184, 0.04)). Completely still when untouched.
 *
 * Interactive Mode (Landing Page '/' Only):
 *   On mousemove / touchstart / touchmove within ~180px, nearby circles gently
 *   pull toward the pointer, scale slightly, and highlight in deep blue
 *   (#1d4ed8 / #1e3a8a), then smoothly ease back via damped spring physics.
 *   Stops requestAnimationFrame completely when settled.
 *
 * Static Mode (Teacher Login '/login' & All Dashboard Pages):
 *   Zero pointer/touch listeners and zero requestAnimationFrame loops.
 */
(function () {
  if (typeof window === "undefined") return;

  let canvas = document.getElementById("bg-circles");
  if (!canvas) {
    canvas = document.createElement("canvas");
    canvas.id = "bg-circles";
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

  const currentPath = window.location ? window.location.pathname : "";
  const isLandingPage =
    (currentPath === "/" || currentPath === "/index.html") &&
    canvas.getAttribute("data-interactive") !== "false";

  const prefersReducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const MIN_RADIUS = 8;
  const MAX_RADIUS = 28;
  const CELL_SIZE = 96;
  const MIN_GAP = 22;

  const WARP_RADIUS = 185;
  const WARP_RADIUS_SQ = WARP_RADIUS * WARP_RADIUS;
  const LINK_DIST = 115;
  const LINK_DIST_SQ = LINK_DIST * LINK_DIST;
  const FOCAL_LENGTH = 360;
  const WELL_DEPTH = 130;
  const MAG_PULL = 0.24;

  const SPRING_K = 170;
  const DAMPING = 20;
  const ENERGY_RISE_RATE = 13;
  const ENERGY_DECAY_RATE = 4.4;

  const IDLE_R = 148;
  const IDLE_G = 163;
  const IDLE_B = 184;
  const IDLE_STROKE_ALPHA = 0.22;
  const IDLE_FILL_ALPHA = 0.04;

  const MID_R = 29;
  const MID_G = 78;
  const MID_B = 216;
  const DEEP_R = 30;
  const DEEP_G = 58;
  const DEEP_B = 138;

  let width = window.innerWidth;
  let height = window.innerHeight;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

  let cCount = 0;
  let cRestX = new Float32Array(0);
  let cRestY = new Float32Array(0);
  let cRadius = new Float32Array(0);
  let cX = new Float32Array(0);
  let cY = new Float32Array(0);
  let cVX = new Float32Array(0);
  let cVY = new Float32Array(0);
  let cEnergy = new Float32Array(0);
  let cDepth = new Float32Array(0);

  let pointerActive = false;
  let pointerX = -9999;
  let pointerY = -9999;
  let rafId = null;
  let lastTime = 0;

  function buildCircles() {
    const cols = Math.max(1, Math.ceil((width + CELL_SIZE) / CELL_SIZE));
    const rows = Math.max(1, Math.ceil((height + CELL_SIZE) / CELL_SIZE));

    const placedX = [];
    const placedY = [];
    const placedR = [];

    for (let row = 0; row < rows; row += 1) {
      for (let col = 0; col < cols; col += 1) {
        if (Math.random() < 0.15) continue;

        const r = MIN_RADIUS + Math.random() * (MAX_RADIUS - MIN_RADIUS);
        const pad = Math.min(CELL_SIZE * 0.34, r * 0.4 + 10);
        const cx =
          col * CELL_SIZE +
          pad +
          Math.random() * Math.max(8, CELL_SIZE - pad * 2);
        const cy =
          row * CELL_SIZE +
          pad +
          Math.random() * Math.max(8, CELL_SIZE - pad * 2);

        if (
          cx < -MAX_RADIUS ||
          cx > width + MAX_RADIUS ||
          cy < -MAX_RADIUS ||
          cy > height + MAX_RADIUS
        ) {
          continue;
        }

        let overlaps = false;
        for (let i = placedX.length - 1; i >= 0; i -= 1) {
          const dx = cx - placedX[i];
          const dy = cy - placedY[i];
          const minDist = r + placedR[i] + MIN_GAP;
          if (dx * dx + dy * dy < minDist * minDist) {
            overlaps = true;
            break;
          }
        }

        if (!overlaps) {
          placedX.push(cx);
          placedY.push(cy);
          placedR.push(r);
        }
      }
    }

    cCount = placedX.length;
    cRestX = Float32Array.from(placedX);
    cRestY = Float32Array.from(placedY);
    cRadius = Float32Array.from(placedR);
    cX = Float32Array.from(placedX);
    cY = Float32Array.from(placedY);
    cVX = new Float32Array(cCount);
    cVY = new Float32Array(cCount);
    cEnergy = new Float32Array(cCount);
    cDepth = new Float32Array(cCount);
  }

  function resizeCanvas() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    buildCircles();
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

  function stepSimulation(dt) {
    let anyMoving = false;
    const dampFactor = DAMPING * dt;
    const riseBlend = 1 - Math.exp(-ENERGY_RISE_RATE * dt);
    const decayBlend = 1 - Math.exp(-ENERGY_DECAY_RATE * dt);

    for (let i = 0; i < cCount; i += 1) {
      const rx = cRestX[i];
      const ry = cRestY[i];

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
          tEnergy = Math.pow(falloff, 0.7);
          tDepth = prefersReducedMotion ? falloff * 0.4 : falloff;

          if (!prefersReducedMotion) {
            const z = WELL_DEPTH * falloff;
            const perspScale = FOCAL_LENGTH / (FOCAL_LENGTH + z);
            const radialScale = perspScale * (1 - MAG_PULL * falloff);
            tx = pointerX + dx * radialScale;
            ty = pointerY + dy * radialScale;
          }
        }
      }

      const x = cX[i];
      const y = cY[i];
      let vx = cVX[i];
      let vy = cVY[i];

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

        cX[i] = x + vx * dt;
        cY[i] = y + vy * dt;
        cVX[i] = vx;
        cVY[i] = vy;
        anyMoving = true;
      } else {
        cX[i] = tx;
        cY[i] = ty;
        cVX[i] = 0;
        cVY[i] = 0;
      }

      const prevE = cEnergy[i];
      const eBlend = tEnergy > prevE ? riseBlend : decayBlend;
      const nextE = prevE + (tEnergy - prevE) * eBlend;
      if (Math.abs(nextE) < 0.002 && tEnergy === 0) {
        cEnergy[i] = 0;
      } else {
        cEnergy[i] = nextE;
        if (Math.abs(tEnergy - nextE) > 0.002 || nextE > 0.002) {
          anyMoving = true;
        }
      }

      const prevD = cDepth[i];
      const dBlend = tDepth > prevD ? riseBlend : decayBlend;
      const nextD = prevD + (tDepth - prevD) * dBlend;
      cDepth[i] = Math.abs(nextD) < 0.002 && tDepth === 0 ? 0 : nextD;
    }

    return anyMoving;
  }

  function heroAttenuation(x, y) {
    if (!isLandingPage) return 1;
    const dx = (x - width * 0.5) / Math.max(160, Math.min(340, width * 0.34));
    const dy = (y - height * 0.52) / Math.max(120, Math.min(220, height * 0.24));
    const r2 = dx * dx + dy * dy;
    if (r2 >= 1.4) return 1;
    const t = Math.max(0, Math.min(1, r2 / 1.4));
    return 0.62 + 0.38 * t;
  }

  function renderFrame() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const activeIndices = [];

    // 1. Calm resting circles (no lines at rest)
    ctx.fillStyle = `rgba(${IDLE_R},${IDLE_G},${IDLE_B},${IDLE_FILL_ALPHA})`;
    ctx.strokeStyle = `rgba(${IDLE_R},${IDLE_G},${IDLE_B},${IDLE_STROKE_ALPHA})`;
    ctx.lineWidth = 1.1;

    ctx.beginPath();
    for (let i = 0; i < cCount; i += 1) {
      const e = cEnergy[i];
      const moved =
        Math.abs(cX[i] - cRestX[i]) > 0.06 || Math.abs(cY[i] - cRestY[i]) > 0.06;
      if (e > 0.015 || moved) {
        activeIndices.push(i);
      } else {
        const rx = cRestX[i];
        const ry = cRestY[i];
        const r = cRadius[i];
        ctx.moveTo(rx + r, ry);
        ctx.arc(rx, ry, r, 0, Math.PI * 2);
      }
    }
    ctx.fill();
    ctx.stroke();

    // 2. Active-only connecting lines between nearby active circles (< 115px)
    if (isLandingPage && activeIndices.length >= 2) {
      ctx.lineWidth = 0.8;
      ctx.lineCap = "round";

      for (let aIdx = 0; aIdx < activeIndices.length; aIdx += 1) {
        const i = activeIndices[aIdx];
        const ei = cEnergy[i];
        if (ei <= 0.02) continue;
        const xi = cX[i];
        const yi = cY[i];

        for (let bIdx = aIdx + 1; bIdx < activeIndices.length; bIdx += 1) {
          const j = activeIndices[bIdx];
          const ej = cEnergy[j];
          if (ej <= 0.02) continue;
          const xj = cX[j];
          const yj = cY[j];

          const dx = xj - xi;
          const dy = yj - yi;
          const distSq = dx * dx + dy * dy;
          if (distSq >= LINK_DIST_SQ) continue;

          const dist = Math.sqrt(distSq);
          const distFactor = 1 - dist / LINK_DIST;
          const energyFactor = (ei + ej) * 0.5;
          const atten = heroAttenuation((xi + xj) * 0.5, (yi + yj) * 0.5);
          const lineAlpha = Math.min(0.32, 0.31 * distFactor * energyFactor * atten);
          if (lineAlpha <= 0.008) continue;

          // Blend smoothly from #1d4ed8 (29,78,216) -> #4f46e5 (79,70,229)
          const mixT = Math.min(1, energyFactor);
          const lr = Math.round(29 + (79 - 29) * mixT);
          const lg = Math.round(78 + (70 - 78) * mixT);
          const lb = Math.round(216 + (229 - 216) * mixT);

          ctx.strokeStyle = `rgba(${lr},${lg},${lb},${lineAlpha.toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(xi, yi);
          ctx.lineTo(xj, yj);
          ctx.stroke();
        }
      }
    }

    // 3. Active highlighted circles
    for (let k = 0; k < activeIndices.length; k += 1) {
      const i = activeIndices[k];
      const x = cX[i];
      const y = cY[i];
      const e = cEnergy[i];
      const depth = cDepth[i];
      const r = cRadius[i] * (1 + depth * 0.24);
      const atten = heroAttenuation(x, y);

      if (e > 0.25) {
        const glowStrength = (e - 0.25) / 0.75;
        ctx.fillStyle = `rgba(29,78,216,${(0.08 * glowStrength * atten).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(x, y, r * (1.28 + glowStrength * 0.16), 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = colorForEnergy(e, IDLE_FILL_ALPHA, 0.16 * atten);
      ctx.strokeStyle = colorForEnergy(e, IDLE_STROKE_ALPHA, 0.88 * atten);
      ctx.lineWidth = 1.1 + e * 1.1;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  function loop(now) {
    rafId = null;
    if (!isLandingPage || document.hidden) return;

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
