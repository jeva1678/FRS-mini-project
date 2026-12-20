/**
 * FRS — Interactive 2D Mathematical Matrix / Coordinate Grid
 *
 * Calm Resting State:
 *   36px coordinate lines (rgba(148, 163, 184, 0.16)) & intersection dots,
 *   zero animation frames when idle.
 *
 * Subtle Pointer / Touch Reaction:
 *   Smoothly darkens lines & intersection dots within a ~140px radius around
 *   the cursor/touch to slate/indigo (rgba(49, 46, 129, 0.5)), fading out
 *   smoothly over ~400ms after the pointer moves past or leaves.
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

  const SPACING = 36;
  const RADIUS = 140;
  const TRAIL_MAX = 16;

  let width = window.innerWidth;
  let height = window.innerHeight;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

  // Trail of recent pointer positions: { x, y, alpha }
  const trail = [];
  let pointerActive = false;
  let pointerX = -9999;
  let pointerY = -9999;
  let rafId = null;
  let lastTime = 0;

  function resizeCanvas() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    drawFrame(performance.now(), true);
  }

  function addTrailPoint(x, y) {
    pointerX = x;
    pointerY = y;
    pointerActive = true;

    const last = trail[trail.length - 1];
    if (!last || Math.hypot(x - last.x, y - last.y) >= 10) {
      trail.push({ x, y, alpha: 1.0 });
      if (trail.length > TRAIL_MAX) trail.shift();
    } else {
      last.x = x;
      last.y = y;
      last.alpha = 1.0;
    }

    if (rafId === null && !document.hidden) {
      lastTime = performance.now();
      rafId = requestAnimationFrame(loop);
    }
  }

  window.addEventListener("mousemove", (e) => addTrailPoint(e.clientX, e.clientY), { passive: true });
  window.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches && e.touches[0]) {
        addTrailPoint(e.touches[0].clientX, e.touches[0].clientY);
      }
    },
    { passive: true }
  );
  window.addEventListener(
    "touchmove",
    (e) => {
      if (e.touches && e.touches[0]) {
        addTrailPoint(e.touches[0].clientX, e.touches[0].clientY);
      }
    },
    { passive: true }
  );

  function clearPointer() {
    pointerActive = false;
  }

  document.addEventListener("mouseleave", clearPointer, { passive: true });
  window.addEventListener("blur", clearPointer, { passive: true });
  window.addEventListener("touchend", clearPointer, { passive: true });
  window.addEventListener("touchcancel", clearPointer, { passive: true });

  function drawBaseGrid() {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 0; x <= width; x += SPACING) {
      const px = x + 0.5;
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
    }
    for (let y = 0; y <= height; y += SPACING) {
      const py = y + 0.5;
      ctx.moveTo(0, py);
      ctx.lineTo(width, py);
    }
    ctx.stroke();

    ctx.fillStyle = "rgba(148, 163, 184, 0.25)";
    for (let x = 0; x <= width; x += SPACING) {
      for (let y = 0; y <= height; y += SPACING) {
        ctx.fillRect(x - 0.5, y - 0.5, 2, 2);
      }
    }
  }

  function drawDarkenedRegion(cx, cy, alpha) {
    if (alpha <= 0.01) return;

    const minX = Math.max(0, Math.floor((cx - RADIUS) / SPACING) * SPACING);
    const maxX = Math.min(width, Math.ceil((cx + RADIUS) / SPACING) * SPACING);
    const minY = Math.max(0, Math.floor((cy - RADIUS) / SPACING) * SPACING);
    const maxY = Math.min(height, Math.ceil((cy + RADIUS) / SPACING) * SPACING);

    const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, RADIUS);
    grad.addColorStop(0, `rgba(49, 46, 129, ${(0.5 * alpha).toFixed(3)})`);
    grad.addColorStop(0.45, `rgba(30, 41, 59, ${(0.32 * alpha).toFixed(3)})`);
    grad.addColorStop(1, "rgba(148, 163, 184, 0)");

    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, RADIUS, 0, Math.PI * 2);
    ctx.clip();

    ctx.strokeStyle = grad;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = minX; x <= maxX; x += SPACING) {
      const px = x + 0.5;
      ctx.moveTo(px, minY);
      ctx.lineTo(px, maxY);
    }
    for (let y = minY; y <= maxY; y += SPACING) {
      const py = y + 0.5;
      ctx.moveTo(minX, py);
      ctx.lineTo(maxX, py);
    }
    ctx.stroke();

    ctx.fillStyle = grad;
    for (let x = minX; x <= maxX; x += SPACING) {
      for (let y = minY; y <= maxY; y += SPACING) {
        ctx.fillRect(x - 1, y - 1, 2.5, 2.5);
      }
    }
    ctx.restore();
  }

  function drawFrame(now, staticOnly = false) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    drawBaseGrid();

    if (staticOnly) return;

    for (let i = 0; i < trail.length; i += 1) {
      const pt = trail[i];
      drawDarkenedRegion(pt.x, pt.y, pt.alpha);
    }
  }

  function loop(now) {
    rafId = null;
    if (document.hidden) return;

    const dt = Math.min(0.05, Math.max(0.004, (now - lastTime) / 1000));
    lastTime = now;

    // ~400ms smooth fade-out (e^(-0.40 / 0.085) ~= 0.009)
    const decay = Math.exp(-dt / 0.085);

    if (pointerActive && trail.length > 0) {
      const head = trail[trail.length - 1];
      head.x = pointerX;
      head.y = pointerY;
      head.alpha = 1.0;
    }

    for (let i = trail.length - 1; i >= 0; i -= 1) {
      if (!(pointerActive && i === trail.length - 1)) {
        trail[i].alpha *= decay;
      }
      if (trail[i].alpha < 0.012) {
        trail.splice(i, 1);
      }
    }

    drawFrame(now, false);

    if (trail.length > 0) {
      rafId = requestAnimationFrame(loop);
    }
  }

  window.addEventListener("resize", resizeCanvas, { passive: true });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  });

  resizeCanvas();
})();
