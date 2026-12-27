/**
 * FRS — Math Lab Face-Space Morph Slider (Pure JS Canvas + Live PCA Basis)
 * Reuses window.frsMathLab basis loaded by math-lab-inspector.js.
 */
(function () {
  if (typeof window === "undefined") return;

  let morphAnimId = null;
  let morphDir = 1;
  let morphLastTs = 0;

  const prefersReducedMotion = () =>
    Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  function escapeText(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getBasis() {
    return window.frsMathLab ? window.frsMathLab.getBasis() : null;
  }

  function stopMorphPlay() {
    if (morphAnimId !== null) {
      cancelAnimationFrame(morphAnimId);
      morphAnimId = null;
    }
    morphLastTs = 0;
    const label = document.getElementById("morph-play-label");
    if (label) label.textContent = "Play Morph";
  }

  function reconstructFromWeights(basis, weights, k) {
    const D = basis.D;
    const out = basis.mu.slice();
    for (let j = 0; j < k; j++) {
      const wj = weights[j] || 0;
      const ef = basis.eigenfaces[j];
      if (!ef) continue;
      for (let i = 0; i < D; i++) {
        out[i] += wj * ef[i];
      }
    }
    return out;
  }

  function euclideanDist(a, b, k) {
    let sumSq = 0;
    for (let i = 0; i < k; i++) {
      const d = (a[i] || 0) - (b[i] || 0);
      sumSq += d * d;
    }
    return Math.sqrt(sumSq);
  }

  function renderMorph() {
    const basis = getBasis();
    if (!basis || !basis.ready || !Array.isArray(basis.students) || basis.students.length < 2) {
      return;
    }

    const selA = document.getElementById("morph-student-a");
    const selB = document.getElementById("morph-student-b");
    const kSlider = document.getElementById("morph-k-slider");
    const alphaSlider = document.getElementById("morph-alpha-slider");

    const rollA = String(selA ? selA.value : "").trim().toUpperCase();
    const rollB = String(selB ? selB.value : "").trim().toUpperCase();
    const stuA = basis.students.find((s) => s.roll_number === rollA) || basis.students[0];
    const stuB = basis.students.find((s) => s.roll_number === rollB) || basis.students[1];
    if (!stuA || !stuB) return;

    const maxK = Number(basis.kMax || 1);
    const k = Math.max(1, Math.min(maxK, Number(kSlider ? kSlider.value : maxK)));
    const alpha = Math.max(0, Math.min(1, Number(alphaSlider ? alphaSlider.value : 0.5)));

    const kBadge = document.getElementById("morph-k-badge");
    if (kBadge) kBadge.textContent = `k = ${k}`;

    const [h, w] = basis.shape;
    const wA = stuA.meanWeights.slice(0, k);
    const wB = stuB.meanWeights.slice(0, k);
    const wMix = new Array(k);
    for (let i = 0; i < k; i++) {
      wMix[i] = (1 - alpha) * (wA[i] || 0) + alpha * (wB[i] || 0);
    }

    const faceA = reconstructFromWeights(basis, wA, k);
    const faceB = reconstructFromWeights(basis, wB, k);
    const faceMix = reconstructFromWeights(basis, wMix, k);

    if (window.frsMathLab && typeof window.frsMathLab.renderGrayscaleCanvas === "function") {
      window.frsMathLab.renderGrayscaleCanvas("morph-canvas-a", faceA, w, h);
      window.frsMathLab.renderGrayscaleCanvas("morph-canvas-mix", faceMix, w, h);
      window.frsMathLab.renderGrayscaleCanvas("morph-canvas-b", faceB, w, h);
    }

    const labelA = document.getElementById("morph-label-a");
    const labelB = document.getElementById("morph-label-b");
    if (labelA) labelA.textContent = `${stuA.roll_number} · ${stuA.name}`;
    if (labelB) labelB.textContent = `${stuB.roll_number} · ${stuB.name}`;

    const alphaReadout = document.getElementById("morph-alpha-readout");
    if (alphaReadout) alphaReadout.textContent = `α = ${alpha.toFixed(2)}`;

    const formulaLive = document.getElementById("morph-formula-live");
    if (formulaLive) {
      formulaLive.textContent = `w(${alpha.toFixed(2)}) = ${(1 - alpha).toFixed(2)}·w_A + ${alpha.toFixed(2)}·w_B`;
    }

    const distTotal = euclideanDist(wA, wB, k);
    const distA = euclideanDist(wMix, wA, k);
    const distB = euclideanDist(wMix, wB, k);

    const totalEl = document.getElementById("morph-total-dist");
    const distAEl = document.getElementById("morph-dist-a");
    const distBEl = document.getElementById("morph-dist-b");
    if (totalEl) totalEl.textContent = `‖w_B − w_A‖₂ = ${distTotal.toFixed(1)}`;
    if (distAEl) distAEl.textContent = distA.toFixed(1);
    if (distBEl) distBEl.textContent = distB.toFixed(1);

    const denom = Math.max(1e-6, distTotal);
    const barA = document.getElementById("morph-bar-a");
    const barB = document.getElementById("morph-bar-b");
    if (barA) barA.style.width = `${Math.round(Math.min(100, (distA / denom) * 100))}%`;
    if (barB) barB.style.width = `${Math.round(Math.min(100, (distB / denom) * 100))}%`;

    const pill = document.getElementById("morph-decision-pill");
    if (pill) {
      if (Math.abs(alpha - 0.5) <= 0.02 || distTotal < 1e-6) {
        pill.textContent = "Decision Boundary Midpoint";
        pill.className = "rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1 font-mono-math text-xs font-semibold text-indigo-700";
      } else if (distA < distB) {
        pill.textContent = `Closest to ${stuA.roll_number} (A)`;
        pill.className = "rounded-full border border-blue-200 bg-blue-50 px-3 py-1 font-mono-math text-xs font-semibold text-blue-700";
      } else {
        pill.textContent = `Closest to ${stuB.roll_number} (B)`;
        pill.className = "rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 font-mono-math text-xs font-semibold text-emerald-700";
      }
    }
  }

  function hydrateMorphUI(basis) {
    const empty = document.getElementById("morph-empty");
    const emptyText = document.getElementById("morph-empty-text");
    const content = document.getElementById("morph-content");

    if (!basis || !basis.ready) {
      if (empty) empty.classList.remove("hidden");
      if (content) content.classList.add("hidden");
      if (emptyText) emptyText.textContent = (basis && basis.reason) || "Enroll at least 2 face samples to launch Face-Space Morph.";
      return;
    }

    if (!Array.isArray(basis.students) || basis.students.length < 2) {
      if (empty) empty.classList.remove("hidden");
      if (content) content.classList.add("hidden");
      if (emptyText) emptyText.textContent = "Enroll at least 2 distinct students to morph between identities in Face-Space.";
      return;
    }

    if (empty) empty.classList.add("hidden");
    if (content) content.classList.remove("hidden");

    const optionsHtml = basis.students
      .map((s) => `<option value="${escapeText(s.roll_number)}">${escapeText(s.roll_number)} — ${escapeText(s.name)} (${s.sampleCount})</option>`)
      .join("");

    const selA = document.getElementById("morph-student-a");
    const selB = document.getElementById("morph-student-b");
    if (selA) {
      const prevA = selA.value;
      selA.innerHTML = optionsHtml;
      selA.value = prevA && basis.students.some((s) => s.roll_number === prevA)
        ? prevA
        : basis.students[0].roll_number;
    }
    if (selB) {
      const prevB = selB.value;
      selB.innerHTML = optionsHtml;
      selB.value = prevB && basis.students.some((s) => s.roll_number === prevB)
        ? prevB
        : basis.students[1].roll_number;
    }

    const kSlider = document.getElementById("morph-k-slider");
    if (kSlider) {
      kSlider.max = String(Math.max(1, basis.kMax));
      if (Number(kSlider.value) > basis.kMax) {
        kSlider.value = String(basis.kMax);
      }
      if (Number(kSlider.value) < 1) {
        kSlider.value = "1";
      }
    }

    renderMorph();
  }

  function stepMorphAnimation(ts) {
    if (!morphLastTs) morphLastTs = ts;
    const dt = (ts - morphLastTs) / 1000;
    morphLastTs = ts;

    const slider = document.getElementById("morph-alpha-slider");
    if (!slider) {
      stopMorphPlay();
      return;
    }

    let next = Number(slider.value) + morphDir * dt * 0.45;
    if (next >= 1) {
      next = 1;
      morphDir = -1;
    } else if (next <= 0) {
      next = 0;
      morphDir = 1;
    }
    slider.value = next.toFixed(2);
    renderMorph();
    morphAnimId = requestAnimationFrame(stepMorphAnimation);
  }

  document.addEventListener("DOMContentLoaded", () => {
    window.addEventListener("frs-inspector-basis-ready", (evt) => {
      hydrateMorphUI(evt.detail);
    });

    // If basis already loaded before listener attached
    const existing = getBasis();
    if (existing) hydrateMorphUI(existing);

    document.querySelectorAll(".ml-subview-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.getAttribute("data-ml-view") !== "morph") {
          stopMorphPlay();
        }
      });
    });

    document.getElementById("morph-student-a")?.addEventListener("change", renderMorph);
    document.getElementById("morph-student-b")?.addEventListener("change", renderMorph);
    document.getElementById("morph-k-slider")?.addEventListener("input", renderMorph);
    document.getElementById("morph-alpha-slider")?.addEventListener("input", () => {
      stopMorphPlay();
      renderMorph();
    });

    document.getElementById("morph-swap-btn")?.addEventListener("click", () => {
      const selA = document.getElementById("morph-student-a");
      const selB = document.getElementById("morph-student-b");
      if (!selA || !selB) return;
      const tmp = selA.value;
      selA.value = selB.value;
      selB.value = tmp;
      renderMorph();
    });

    document.querySelectorAll(".morph-preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopMorphPlay();
        const slider = document.getElementById("morph-alpha-slider");
        if (slider) {
          slider.value = String(btn.getAttribute("data-morph-alpha") || "0.5");
          renderMorph();
        }
      });
    });

    document.getElementById("morph-play-btn")?.addEventListener("click", () => {
      if (prefersReducedMotion()) {
        if (typeof window.showToast === "function") {
          window.showToast("Auto-morph disabled (prefers-reduced-motion).", "info");
        }
        return;
      }
      if (morphAnimId !== null) {
        stopMorphPlay();
        return;
      }
      const label = document.getElementById("morph-play-label");
      if (label) label.textContent = "Pause Morph";
      morphLastTs = 0;
      morphAnimId = requestAnimationFrame(stepMorphAnimation);
    });

    document.getElementById("morph-refresh-btn")?.addEventListener("click", () => {
      if (window.frsMathLab && typeof window.frsMathLab.ensureBasisLoaded === "function") {
        window.frsMathLab.ensureBasisLoaded(true);
      }
    });
  });
})();
