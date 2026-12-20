/**
 * FRS — Clean 2D HTML5 Mathematical Matrix / Coordinate Grid
 * Static, zero-CPU resting state with 36px coordinate lines and intersection dots.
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

  function drawGrid() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = window.innerWidth;
    const height = window.innerHeight;

    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    // Crisp 1px vertical and horizontal coordinate lines (36px spacing)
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

    // Subtle dot markers at each intersection
    ctx.fillStyle = "rgba(148, 163, 184, 0.25)";
    for (let x = 0; x <= width; x += SPACING) {
      for (let y = 0; y <= height; y += SPACING) {
        ctx.fillRect(x - 0.5, y - 0.5, 2, 2);
      }
    }
  }

  window.addEventListener("resize", drawGrid, { passive: true });
  drawGrid();
})();
