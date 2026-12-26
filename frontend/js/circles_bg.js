/**
 * FRS — Polished 3-Tier Depth Scattered Circles Background
 *
 * Landing Page ('/') Only (Interactive):
 *   - 3 depth tiers (0.4 far: 6–10px, 0.7 mid: 12–20px, 1.0 near: 22–34px)
 *     with hero-safe spacing & subtle idle micro-float (~1.5px).
 *   - Within ~190px of cursor/touch: depth-weighted spring pull, #1d4ed8 -> #4f46e5
 *     highlight, concentric outer halo ring + 2–3px center dot for closest
 *     circles (< 95px), and active-only 0.8px #4f46e5 proximity lines (< 110px).
 *   - Click / tap ripple waves (0 -> 240px) that gently nudge nearby circles.
 *
 * Teacher Login ('/login') & All Dashboard Pages (Static):
 *   - Single static render on load & resize; zero rAF loops or pointer listeners.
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

  // 3-tier depth configuration (crisp resting visibility behind 3px clear glass)
  const DEPTH_TIERS = [
    { depth: 0.4, minR: 6, maxR: 10, strokeAlpha: 0.30 },
    { depth: 0.7, minR: 12, maxR: 20, strokeAlpha: 0.32 },
    { depth: 1.0, minR: 22, maxR: 34, strokeAlpha: 0.34 },
  ];

  const CELL_SIZE = 94;
  const MIN_GAP = 20;

  // Pointer & cluster parameters
  const WARP_RADIUS = 210;
  const WARP_RADIUS_SQ = WARP_RADIUS * WARP_RADIUS;
  const CLOSE_RADIUS = 95;
  const LINK_DIST = 110;
  const LINK_DIST_SQ = LINK_DIST * LINK_DIST;
  const FOCAL_LENGTH = 360;
  const WELL_DEPTH = 125;
  const MAG_PULL = 0.23;

  // Soft damped spring physics
  const SPRING_K = 165;
  const DAMPING = 21;
  const ENERGY_RISE_RATE = 13;
  const ENERGY_DECAY_RATE = 4.4;

  // Palette: richer slate / indigo resting circles -> #1d4ed8 -> #4f46e5 active
  const IDLE_R = 71;
  const IDLE_G = 85;
  const IDLE_B = 105;
  const IDLE_FILL_ALPHA = 0.04;

  const MID_R = 29;
  const MID_G = 78;
  const MID_B = 216;
  const INDIGO_R = 79;
  const INDIGO_G = 70;
  const INDIGO_B = 229;

  let width = window.innerWidth;
  let height = window.innerHeight;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

  let cCount = 0;
  let cRestX = new Float32Array(0);
  let cRestY = new Float32Array(0);
  let cRadius = new Float32Array(0);
  let cDepthTier = new Float32Array(0);
  let cBaseStrokeAlpha = new Float32Array(0);
  let cPhase = new Float32Array(0);
  let cX = new Float32Array(0);
  let cY = new Float32Array(0);
  let cVX = new Float32Array(0);
  let cVY = new Float32Array(0);
  let cEnergy = new Float32Array(0);
  let cClose = new Float32Array(0);
  let cDirX = new Float32Array(0);
  let cDirY = new Float32Array(0);

  // Expanding tap/click ripple waves
  const ripples = [];

  let pointerActive = false;
  let pointerX = -9999;
  let pointerY = -9999;
  let rafId = null;
  let lastTime = 0;
  let elapsed = 0;

  function heroAttenuation() {
    // Keep circles visible directly behind the translucent acrylic hero glass
    return 1;
  }

  function buildCircles() {
    const cols = Math.max(1, Math.ceil((width + CELL_SIZE) / CELL_SIZE));
    const rows = Math.max(1, Math.ceil((height + CELL_SIZE) / CELL_SIZE));

    const placedX = [];
    const placedY = [];
    const placedR = [];
    const placedDepth = [];
    const placedAlpha = [];
    const placedPhase = [];

    for (let row = 0; row < rows; row += 1) {
      for (let col = 0; col < cols; col += 1) {
        const approxX = (col + 0.5) * CELL_SIZE;
        const approxY = (row + 0.5) * CELL_SIZE;
        const atten = heroAttenuation(approxX, approxY);
        // Slightly reduce density right behind the center hero headline & buttons
        const skipChance = atten < 0.75 ? 0.48 : 0.16;
        if (Math.random() < skipChance) continue;

        const tierRoll = Math.random();
        const tier =
          tierRoll < 0.40 ? DEPTH_TIERS[0] : tierRoll < 0.78 ? DEPTH_TIERS[1] : DEPTH_TIERS[2];
        const r = tier.minR + Math.random() * (tier.maxR - tier.minR);
        const pad = Math.min(CELL_SIZE * 0.32, r * 0.35 + 10);
        const cx =
          col * CELL_SIZE +
          pad +
          Math.random() * Math.max(8, CELL_SIZE - pad * 2);
        const cy =
          row * CELL_SIZE +
          pad +
          Math.random() * Math.max(8, CELL_SIZE - pad * 2);

        if (cx < -36 || cx > width + 36 || cy < -36 || cy > height + 36) continue;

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
          placedDepth.push(tier.depth);
          placedAlpha.push(tier.strokeAlpha);
          placedPhase.push(Math.random() * Math.PI * 2);
        }
      }
    }

    cCount = placedX.length;
    cRestX = Float32Array.from(placedX);
    cRestY = Float32Array.from(placedY);
    cRadius = Float32Array.from(placedR);
    cDepthTier = Float32Array.from(placedDepth);
    cBaseStrokeAlpha = Float32Array.from(placedAlpha);
    cPhase = Float32Array.from(placedPhase);
    cX = Float32Array.from(placedX);
    cY = Float32Array.from(placedY);
    cVX = new Float32Array(cCount);
    cVY = new Float32Array(cCount);
    cEnergy = new Float32Array(cCount);
    cClose = new Float32Array(cCount);
    cDirX = new Float32Array(cCount);
    cDirY = new Float32Array(cCount);
    cDirX.fill(1);
  }

  function startLoop() {
    if (!isLandingPage) return;
    if (rafId === null && !document.hidden) {
      lastTime = performance.now();
      rafId = requestAnimationFrame(loop);
    }
  }

  function resizeCanvas() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    buildCircles();
    renderFrame();
    if (isLandingPage && !prefersReducedMotion) {
      startLoop();
    }
  }

  function setPointer(x, y) {
    if (!isLandingPage) return;
    pointerX = x;
    pointerY = y;
    pointerActive = true;
    startLoop();
  }

  function clearPointer() {
    if (!isLandingPage) return;
    pointerActive = false;
    startLoop();
  }

  function spawnRipple(x, y, target) {
    if (!isLandingPage || prefersReducedMotion) return;
    if (target && target.closest && target.closest("a, button, input, select, textarea, label")) {
      return;
    }
    ripples.push({ x, y, radius: 0, maxRadius: 240, speed: 340, alpha: 0.42 });
    if (ripples.length > 5) ripples.shift();
    startLoop();
  }

  if (isLandingPage) {
    window.addEventListener("mousemove", (e) => setPointer(e.clientX, e.clientY), { passive: true });
    window.addEventListener(
      "touchstart",
      (e) => {
        if (e.touches && e.touches[0]) {
          const t = e.touches[0];
          setPointer(t.clientX, t.clientY);
          spawnRipple(t.clientX, t.clientY, e.target);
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
    window.addEventListener("click", (e) => spawnRipple(e.clientX, e.clientY, e.target), { passive: true });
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

    if (t <= 0.55) {
      const k = t / 0.55;
      r = Math.round(IDLE_R + (MID_R - IDLE_R) * k);
      g = Math.round(IDLE_G + (MID_G - IDLE_G) * k);
      b = Math.round(IDLE_B + (MID_B - IDLE_B) * k);
    } else {
      const k = (t - 0.55) / 0.45;
      r = Math.round(MID_R + (INDIGO_R - MID_R) * k);
      g = Math.round(MID_G + (INDIGO_G - MID_G) * k);
      b = Math.round(MID_B + (INDIGO_B - MID_B) * k);
    }

    const alpha = baseAlpha + (maxAlpha - baseAlpha) * t;
    return `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
  }

  function stepSimulation(dt) {
    elapsed += dt;
    const dampFactor = DAMPING * dt;
    const riseBlend = 1 - Math.exp(-ENERGY_RISE_RATE * dt);
    const decayBlend = 1 - Math.exp(-ENERGY_DECAY_RATE * dt);

    // Advance expanding ripples and nudge circles outward as the wave front crosses them
    for (let rIdx = ripples.length - 1; rIdx >= 0; rIdx -= 1) {
      const rp = ripples[rIdx];
      rp.radius += rp.speed * dt;
      rp.alpha = Math.max(0, 0.42 * (1 - rp.radius / rp.maxRadius));

      for (let i = 0; i < cCount; i += 1) {
        const dx = cX[i] - rp.x;
        const dy = cY[i] - rp.y;
        const dist = Math.hypot(dx, dy);
        const band = Math.abs(dist - rp.radius);
        if (band < 26 && dist > 1) {
          const push = (1 - band / 26) * 260 * cDepthTier[i] * dt;
          cVX[i] += (dx / dist) * push;
          cVY[i] += (dy / dist) * push;
        }
      }

      if (rp.radius >= rp.maxRadius) {
        ripples.splice(rIdx, 1);
      }
    }

    for (let i = 0; i < cCount; i += 1) {
      const tier = cDepthTier[i];
      const idleFloatX = prefersReducedMotion
        ? 0
        : Math.cos(elapsed * 0.55 + cPhase[i]) * 1.4 * tier;
      const idleFloatY = prefersReducedMotion
        ? 0
        : Math.sin(elapsed * 0.65 + cPhase[i]) * 1.6 * tier;

      const rx = cRestX[i] + idleFloatX;
      const ry = cRestY[i] + idleFloatY;

      let tx = rx;
      let ty = ry;
      let tEnergy = 0;
      let tClose = 0;

      if (pointerActive) {
        const dx = rx - pointerX;
        const dy = ry - pointerY;
        const distSq = dx * dx + dy * dy;
        if (distSq < WARP_RADIUS_SQ) {
          const dist = Math.sqrt(distSq);
          const uSq = distSq / WARP_RADIUS_SQ;
          const om = 1 - uSq;
          const falloff = om * om;
          tEnergy = Math.pow(falloff, 0.68);
          tClose = dist < CLOSE_RADIUS ? Math.pow(1 - dist / CLOSE_RADIUS, 1.35) : 0;

          if (dist > 0.5) {
            cDirX[i] = -dx / dist;
            cDirY[i] = -dy / dist;
          }

          if (!prefersReducedMotion) {
            const z = WELL_DEPTH * falloff * tier;
            const perspScale = FOCAL_LENGTH / (FOCAL_LENGTH + z);
            const radialScale = perspScale * (1 - MAG_PULL * falloff * tier);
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
      } else {
        cX[i] = tx;
        cY[i] = ty;
        cVX[i] = 0;
        cVY[i] = 0;
      }

      const prevE = cEnergy[i];
      const eBlend = tEnergy > prevE ? riseBlend : decayBlend;
      const nextE = prevE + (tEnergy - prevE) * eBlend;
      cEnergy[i] = Math.abs(nextE) < 0.002 && tEnergy === 0 ? 0 : nextE;

      const prevC = cClose[i];
      const cBlend = tClose > prevC ? riseBlend : decayBlend;
      const nextC = prevC + (tClose - prevC) * cBlend;
      cClose[i] = Math.abs(nextC) < 0.002 && tClose === 0 ? 0 : nextC;
    }
  }

  function renderFrame() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const activeIndices = [];

    // 1. Resting circles (richer slate/indigo strokes + soft tinted fills for glass refraction)
    for (let i = 0; i < cCount; i += 1) {
      const e = cEnergy[i];
      if (e > 0.015 || cClose[i] > 0.015) {
        activeIndices.push(i);
        continue;
      }
      const x = cX[i];
      const y = cY[i];
      const r = cRadius[i];
      const tier = cDepthTier[i];
      const atten = heroAttenuation(x, y);
      const sAlpha = cBaseStrokeAlpha[i] * atten;

      if (tier >= 1.0) {
        ctx.fillStyle = `rgba(99, 102, 241, ${(0.075 * atten).toFixed(3)})`;
        ctx.strokeStyle = `rgba(79, 70, 229, ${sAlpha.toFixed(3)})`;
        ctx.lineWidth = 1.8;
      } else if (tier >= 0.7) {
        ctx.fillStyle = `rgba(56, 189, 248, ${(0.085 * atten).toFixed(3)})`;
        ctx.strokeStyle = `rgba(79, 70, 229, ${(sAlpha * 0.96).toFixed(3)})`;
        ctx.lineWidth = 1.5;
      } else {
        ctx.fillStyle = `rgba(${IDLE_R}, ${IDLE_G}, ${IDLE_B}, ${(0.055 * atten).toFixed(3)})`;
        ctx.strokeStyle = `rgba(${IDLE_R}, ${IDLE_G}, ${IDLE_B}, ${sAlpha.toFixed(3)})`;
        ctx.lineWidth = 1.3;
      }
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // 2. Active-only proximity lines (< 110px) tinted #4f46e5
    if (isLandingPage && activeIndices.length >= 2) {
      ctx.lineWidth = 0.8;
      ctx.lineCap = "round";

      for (let a = 0; a < activeIndices.length; a += 1) {
        const i = activeIndices[a];
        const ei = cEnergy[i];
        if (ei <= 0.02) continue;
        const xi = cX[i];
        const yi = cY[i];

        for (let b = a + 1; b < activeIndices.length; b += 1) {
          const j = activeIndices[b];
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
          const alpha = Math.min(0.26, 0.26 * distFactor * energyFactor * atten);
          if (alpha <= 0.008) continue;

          ctx.strokeStyle = `rgba(${INDIGO_R},${INDIGO_G},${INDIGO_B},${alpha.toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(xi, yi);
          ctx.lineTo(xj, yj);
          ctx.stroke();
        }
      }
    }

    // 3. Active circles with directional cursor rim gradient, inner sheen & double-ring (< 95px)
    for (let k = 0; k < activeIndices.length; k += 1) {
      const i = activeIndices[k];
      const x = cX[i];
      const y = cY[i];
      const e = cEnergy[i];
      const close = cClose[i];
      const tier = cDepthTier[i];
      const r = cRadius[i] * (1 + e * 0.16 * tier);
      const atten = heroAttenuation(x, y);
      const dirX = cDirX[i];
      const dirY = cDirY[i];

      // Directional inner sheen in rich deep blue (#1d4ed8 -> #1e3a8a)
      const sheenX = x + dirX * r * 0.42;
      const sheenY = y + dirY * r * 0.42;
      const innerSheen = ctx.createRadialGradient(sheenX, sheenY, 0, x, y, r);
      const frontFillAlpha = (IDLE_FILL_ALPHA + 0.20 * e) * atten;
      const backFillAlpha = (IDLE_FILL_ALPHA + 0.08 * e) * atten;
      innerSheen.addColorStop(0, `rgba(${MID_R},${MID_G},${MID_B},${frontFillAlpha.toFixed(3)})`);
      innerSheen.addColorStop(1, `rgba(30,58,138,${backFillAlpha.toFixed(3)})`);

      // Directional lit rim gradient: strong deep blue (#1e3a8a / #1d4ed8) -> #4f46e5
      const rimGrad = ctx.createLinearGradient(
        x + dirX * r,
        y + dirY * r,
        x - dirX * r,
        y - dirY * r
      );
      const frontStrokeAlpha = (cBaseStrokeAlpha[i] + (0.96 - cBaseStrokeAlpha[i]) * e) * atten;
      const midStrokeAlpha = (cBaseStrokeAlpha[i] + (0.78 - cBaseStrokeAlpha[i]) * e) * atten;
      const backStrokeAlpha = (0.22 + 0.48 * e) * atten;

      rimGrad.addColorStop(0, `rgba(30,58,138,${frontStrokeAlpha.toFixed(3)})`);
      rimGrad.addColorStop(0.5, `rgba(${MID_R},${MID_G},${MID_B},${midStrokeAlpha.toFixed(3)})`);
      rimGrad.addColorStop(1, `rgba(${INDIGO_R},${INDIGO_G},${INDIGO_B},${backStrokeAlpha.toFixed(3)})`);

      ctx.fillStyle = innerSheen;
      ctx.strokeStyle = rimGrad;
      ctx.lineWidth = 1.0 + e * 1.15;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Double outer halo ring + tiny 2–3px center dot for closest circles (< 95px)
      if (close > 0.02) {
        const haloAlpha = 0.42 * close * atten;
        ctx.strokeStyle = `rgba(${INDIGO_R},${INDIGO_G},${INDIGO_B},${haloAlpha.toFixed(3)})`;
        ctx.lineWidth = 0.85;
        ctx.beginPath();
        ctx.arc(x, y, r * 1.38, 0, Math.PI * 2);
        ctx.stroke();

        const dotR = 2.0 + close * 1.0;
        ctx.fillStyle = `rgba(${MID_R},${MID_G},${MID_B},${(0.85 * close * atten).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(x, y, dotR, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 4. Tap / click expanding ripple waves
    for (let rIdx = 0; rIdx < ripples.length; rIdx += 1) {
      const rp = ripples[rIdx];
      const atten = heroAttenuation(rp.x, rp.y);
      ctx.strokeStyle = `rgba(${INDIGO_R},${INDIGO_G},${INDIGO_B},${(rp.alpha * atten).toFixed(3)})`;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.arc(rp.x, rp.y, rp.radius, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  function loop(now) {
    rafId = null;
    if (!isLandingPage || document.hidden) return;

    const dt = Math.min(0.033, Math.max(0.004, (now - lastTime) / 1000));
    lastTime = now;

    stepSimulation(dt);
    renderFrame();

    if (!prefersReducedMotion || pointerActive || ripples.length > 0) {
      rafId = requestAnimationFrame(loop);
    }
  }

  window.addEventListener("resize", resizeCanvas, { passive: true });
  if (isLandingPage) {
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      } else if (!document.hidden && (!prefersReducedMotion || pointerActive)) {
        startLoop();
      }
    });
  }

  resizeCanvas();
})();
