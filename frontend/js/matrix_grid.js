/**
 * FRS — Geometric Diagonal Diamond / Triangular Mesh Background
 *
 * Calm Resting State:
 *   Faint ~44px diagonal diamond/triangular vector mesh (rgba(148, 163, 184, 0.14))
 *   with subtle vertex dots, zero animation frames when idle.
 *
 * Deep Blue Cursor & Touch Highlight:
 *   Smoothly transitions lines & vertex dots within a ~150px radius into
 *   rich deep blue (#1e3a8a / rgba(30, 58, 138, 0.75)) on mousemove/touch,
 *   gently fading back to normal over ~450ms.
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

  const SPACING = 44;
  const HALF = SPACING / 2;
  const RADIUS = 150;
  const TRAIL_MAX = 16;

  let width = window.innerWidth;
  let height = window.innerHeight;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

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
    drawFrame(true);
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

  function strokeMeshInBounds(minX, maxX, minY, maxY, strokeStyle, dotStyle, dotSize) {
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = 1;
    ctx.beginPath();

    // Diagonal lines (+45 deg): y - x = k * SPACING
    const kMin1 = Math.floor((minY - maxX) / SPACING);
    const kMax1 = Math.ceil((maxY - minX) / SPACING);
    for (let k = kMin1; k <= kMax1; k += 1) {
      const offset = k * SPACING;
      ctx.moveTo(minX, minX + offset);
      ctx.lineTo(maxX, maxX + offset);
    }

    // Diagonal lines (-45 deg): y + x = k * SPACING
    const kMin2 = Math.floor((minY + minX) / SPACING);
    const kMax2 = Math.ceil((maxY + maxX) / SPACING);
    for (let k = kMin2; k <= kMax2; k += 1) {
      const offset = k * SPACING;
      ctx.moveTo(minX, offset - minX);
      ctx.lineTo(maxX, offset - maxX);
    }

    // Horizontal lines forming triangular/diamond lattice
    const yStart = Math.floor(minY / SPACING) * SPACING;
    for (let y = yStart; y <= maxY; y += SPACING) {
      const py = y + 0.5;
      ctx.moveTo(minX, py);
      ctx.lineTo(maxX, py);
    }

    ctx.stroke();

    // Vertex dots at diamond/triangle intersections
    ctx.fillStyle = dotStyle;
    const halfOffset = dotSize / 2;
    const rowStart = Math.floor(minY / HALF) * HALF;
    const colStart = Math.floor(minX / HALF) * HALF;
    for (let y = rowStart; y <= maxY; y += HALF) {
      const rowIdx = Math.round(y / HALF);
      const isEvenRow = (rowIdx & 1) === 0;
      for (let x = colStart; x <= maxX; x += HALF) {
        const colIdx = Math.round(x / HALF);
        if (((colIdx & 1) === 0) === isEvenRow) {
          ctx.fillRect(x - halfOffset, y - halfOffset, dotSize, dotSize);
        }
      }
    }
  }

  function drawDarkenedRegion(cx, cy, alpha) {
    if (alpha <= 0.01) return;

    const minX = Math.max(0, cx - RADIUS);
    const maxX = Math.min(width, cx + RADIUS);
    const minY = Math.max(0, cy - RADIUS);
    const maxY = Math.min(height, cy + RADIUS);

    const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, RADIUS);
    grad.addColorStop(0, `rgba(30, 58, 138, ${(0.75 * alpha).toFixed(3)})`);
    grad.addColorStop(0.5, `rgba(30, 58, 138, ${(0.34 * alpha).toFixed(3)})`);
    grad.addColorStop(1, "rgba(148, 163, 184, 0)");

    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, RADIUS, 0, Math.PI * 2);
    ctx.clip();

    strokeMeshInBounds(minX, maxX, minY, maxY, grad, grad, 2.5);
    ctx.restore();
  }

  function drawFrame(staticOnly = false) {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    strokeMeshInBounds(
      0,
      width,
      0,
      height,
      "rgba(148, 163, 184, 0.14)",
      "rgba(148, 163, 184, 0.22)",
      2
    );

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

    // ~450ms smooth fade-out (e^(-0.45 / 0.098) ~= 0.01)
    const decay = Math.exp(-dt / 0.098);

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

    drawFrame(false);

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
