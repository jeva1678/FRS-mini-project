/**
 * FRS — Electric Spotlight, Restrained 3D Tilt & Button Specular Sweep
 *
 * Uses a single shared requestAnimationFrame-throttled pointermove listener on
 * document to update --mx and --my across all .ui-interactive and .ui-btn-sweep
 * elements. Respects hover capabilities, touch devices, .ui-flat protected
 * zones, and prefers-reduced-motion.
 */
(function () {
  if (typeof window === "undefined" || typeof document === "undefined") return;

  const prefersReducedMotion =
    window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const canHover =
    window.matchMedia && window.matchMedia("(hover: hover) and (pointer: fine)").matches;

  const PROXIMITY_PAD = 140;
  let lastClientX = -9999;
  let lastClientY = -9999;
  let rafScheduled = false;

  function updateSpotlightFrame() {
    rafScheduled = false;
    const x = lastClientX;
    const y = lastClientY;

    const cards = document.querySelectorAll(".ui-interactive");
    for (let i = 0; i < cards.length; i += 1) {
      const el = cards[i];
      if (el.offsetParent === null) continue;

      const rect = el.getBoundingClientRect();
      const inside =
        x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom;
      const near =
        x >= rect.left - PROXIMITY_PAD &&
        x <= rect.right + PROXIMITY_PAD &&
        y >= rect.top - PROXIMITY_PAD &&
        y <= rect.bottom + PROXIMITY_PAD;

      if (near) {
        const localX = x - rect.left;
        const localY = y - rect.top;
        el.style.setProperty("--mx", `${localX.toFixed(1)}px`);
        el.style.setProperty("--my", `${localY.toFixed(1)}px`);
        el.classList.add("is-spotlight-active");

        if (canHover && !prefersReducedMotion && inside && !el.classList.contains("ui-flat")) {
          const nx = (localX / Math.max(1, rect.width)) * 2 - 1;
          const ny = (localY / Math.max(1, rect.height)) * 2 - 1;
          const maxTilt = el.classList.contains("ui-interactive-lg") || rect.width > 460 ? 3 : 5;
          const rotY = nx * maxTilt;
          const rotX = -ny * maxTilt;
          el.style.transform = `perspective(900px) rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg)`;
        } else if (el.style.transform) {
          el.style.transform = "";
        }
      } else {
        if (el.classList.contains("is-spotlight-active")) {
          el.classList.remove("is-spotlight-active");
        }
        if (el.style.transform) {
          el.style.transform = "";
        }
      }
    }

    const buttons = document.querySelectorAll(".ui-btn-sweep");
    for (let i = 0; i < buttons.length; i += 1) {
      const btn = buttons[i];
      if (btn.offsetParent === null) continue;
      const rect = btn.getBoundingClientRect();
      if (x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom) {
        btn.style.setProperty("--mx", `${(x - rect.left).toFixed(1)}px`);
        btn.style.setProperty("--my", `${(y - rect.top).toFixed(1)}px`);
      }
    }
  }

  function scheduleUpdate(clientX, clientY) {
    lastClientX = clientX;
    lastClientY = clientY;
    if (!rafScheduled) {
      rafScheduled = true;
      requestAnimationFrame(updateSpotlightFrame);
    }
  }

  document.addEventListener(
    "pointermove",
    (e) => {
      if (e.pointerType === "touch") return;
      scheduleUpdate(e.clientX, e.clientY);
    },
    { passive: true }
  );

  document.addEventListener(
    "pointerleave",
    () => {
      lastClientX = -9999;
      lastClientY = -9999;
      if (!rafScheduled) {
        rafScheduled = true;
        requestAnimationFrame(updateSpotlightFrame);
      }
    },
    { passive: true }
  );

  // Touch devices: electric border glow + soft highlight without sticky 3D tilt
  let activeTouchEl = null;

  function clearTouchGlow() {
    if (activeTouchEl) {
      activeTouchEl.classList.remove("is-touch-active");
      activeTouchEl = null;
    }
  }

  function handleTouchAt(target, clientX, clientY) {
    const card = target?.closest?.(".ui-interactive");
    if (activeTouchEl && activeTouchEl !== card) {
      activeTouchEl.classList.remove("is-touch-active");
    }
    if (card) {
      const rect = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${(clientX - rect.left).toFixed(1)}px`);
      card.style.setProperty("--my", `${(clientY - rect.top).toFixed(1)}px`);
      card.classList.add("is-touch-active");
      activeTouchEl = card;
    } else {
      activeTouchEl = null;
    }
  }

  document.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches && e.touches[0]) {
        handleTouchAt(e.target, e.touches[0].clientX, e.touches[0].clientY);
      }
    },
    { passive: true }
  );

  document.addEventListener(
    "touchmove",
    (e) => {
      if (e.touches && e.touches[0]) {
        const t = e.touches[0];
        const hit = document.elementFromPoint(t.clientX, t.clientY);
        handleTouchAt(hit || e.target, t.clientX, t.clientY);
      }
    },
    { passive: true }
  );

  document.addEventListener("touchend", clearTouchGlow, { passive: true });
  document.addEventListener("touchcancel", clearTouchGlow, { passive: true });
})();
