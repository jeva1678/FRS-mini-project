/**
 * FRS — Math Lab Face-Space Morph Slider (100% Client-Side Canvas + Live PCA Basis)
 * Reuses window.frsMathLab basis loaded by math-lab-inspector.js so sliding α
 * updates instantaneously with zero backend requests.
 */
(function () {
  if (typeof window === "undefined") return;

  let morphAnimId = null;
  let morphDir = 1;
  let morphLastTs = 0;
  let smoothRendering = true;

  // Reusable offscreen canvas for fast zero-allocation frame blitting
  const offscreenCanvas = document.createElement("canvas");
  const offscreenCtx = offscreenCanvas.getContext("2d");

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

  function applyReducedMotionState() {
    const playBtn = document.getElementById("morph-play-btn");
    if (!playBtn) return;
    if (prefersReducedMotion()) {
      stopMorphPlay();
      playBtn.disabled = true;
      playBtn.title = "Auto-morph disabled when prefers-reduced-motion is active";
      playBtn.setAttribute("aria-disabled", "true");
    } else {
      playBtn.disabled = false;
      playBtn.title = "Slowly ping-pong morph between Student A and Student B";
      playBtn.setAttribute("aria-disabled", "false");
    }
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

  function drawFaceCanvas(canvasId, vec, srcW, srcH) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !offscreenCtx || !Array.isArray(vec) || vec.length !== srcW * srcH) return;

    if (offscreenCanvas.width !== srcW || offscreenCanvas.height !== srcH) {
      offscreenCanvas.width = srcW;
      offscreenCanvas.height = srcH;
    }
    const img = offscreenCtx.createImageData(srcW, srcH);
    for (let i = 0; i < vec.length; i++) {
      const v = Math.max(0, Math.min(255, Math.round(vec[i])));
      const p = i * 4;
      img.data[p] = v;
      img.data[p + 1] = v;
      img.data[p + 2] = v;
      img.data[p + 3] = 255;
    }
    offscreenCtx.putImageData(img, 0, 0);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.imageSmoothingEnabled = smoothRendering;
    ctx.imageSmoothingQuality = smoothRendering ? "high" : "low";
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(offscreenCanvas, 0, 0, canvas.width, canvas.height);
    canvas.classList.toggle("pixelated", !smoothRendering);
  }

  function euclideanDist(a, b, k) {
    let sumSq = 0;
    for (let i = 0; i < k; i++) {
      const d = (a[i] || 0) - (b[i] || 0);
      sumSq += d * d;
    }
    return Math.sqrt(sumSq);
  }

  function renderTop5Weights(basis, wA, wB, wMix) {
    const container = document.getElementById("morph-top5-weights");
    if (!container) return;

    const count = Math.min(5, wMix.length);
    let maxAbs = 1;
    basis.students.forEach((s) => {
      for (let i = 0; i < count; i++) {
        const val = Math.abs((s.meanWeights && s.meanWeights[i]) || 0);
        if (val > maxAbs) maxAbs = val;
      }
    });

    const rows = [];
    for (let i = 0; i < count; i++) {
      const val = wMix[i] || 0;
      const pct = Math.max(2, Math.min(100, Math.round((Math.abs(val) / maxAbs) * 100)));
      const pos = val >= 0;
      const aVal = (wA[i] || 0).toFixed(1);
      const bVal = (wB[i] || 0).toFixed(1);
      rows.push(`
        <div class="space-y-0.5">
          <div class="flex items-center justify-between gap-2 text-[11px]">
            <span class="font-semibold text-slate-700">w${i + 1}(α)</span>
            <span class="text-[10px] text-slate-400">A:${aVal} → B:${bVal}</span>
            <span class="w-16 text-right font-bold ${pos ? "text-indigo-700" : "text-rose-700"}">${pos ? "+" : ""}${val.toFixed(1)}</span>
          </div>
          <div class="h-2 w-full overflow-hidden rounded bg-slate-200">
            <div class="h-full ${pos ? "bg-indigo-600" : "bg-rose-500"}" style="width:${pct}%"></div>
          </div>
        </div>
      `);
    }
    container.innerHTML = rows.join("");
  }

  function renderSubspacePlot(basis, stuA, stuB, wMix) {
    const canvas = document.getElementById("morph-subspace-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const cw = canvas.width;
    const ch = canvas.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, cw, ch);

    const pad = 34;
    const pts = basis.students.map((s) => ({
      roll: s.roll_number,
      x: Number((s.meanWeights && s.meanWeights[0]) || 0),
      y: Number((s.meanWeights && s.meanWeights[1]) || 0),
    }));
    const ax = Number((stuA.meanWeights && stuA.meanWeights[0]) || 0);
    const ay = Number((stuA.meanWeights && stuA.meanWeights[1]) || 0);
    const bx = Number((stuB.meanWeights && stuB.meanWeights[0]) || 0);
    const by = Number((stuB.meanWeights && stuB.meanWeights[1]) || 0);
    const mx = Number(wMix[0] || 0);
    const my = Number(wMix[1] || 0);

    let minX = Math.min(ax, bx, mx, ...pts.map((p) => p.x));
    let maxX = Math.max(ax, bx, mx, ...pts.map((p) => p.x));
    let minY = Math.min(ay, by, my, ...pts.map((p) => p.y));
    let maxY = Math.max(ay, by, my, ...pts.map((p) => p.y));

    if (maxX - minX < 1e-3) { minX -= 10; maxX += 10; }
    if (maxY - minY < 1e-3) { minY -= 10; maxY += 10; }
    const xMargin = (maxX - minX) * 0.14;
    const yMargin = (maxY - minY) * 0.16;
    minX -= xMargin; maxX += xMargin;
    minY -= yMargin; maxY += yMargin;

    const toX = (v) => pad + ((v - minX) / (maxX - minX)) * (cw - pad * 2);
    const toY = (v) => ch - pad - ((v - minY) / (maxY - minY)) * (ch - pad * 2);

    // Subtle zero axes
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    if (minX <= 0 && maxX >= 0) {
      const zx = toX(0);
      ctx.beginPath(); ctx.moveTo(zx, pad); ctx.lineTo(zx, ch - pad); ctx.stroke();
    }
    if (minY <= 0 && maxY >= 0) {
      const zy = toY(0);
      ctx.beginPath(); ctx.moveTo(pad, zy); ctx.lineTo(cw - pad, zy); ctx.stroke();
    }

    // Plot border & axis labels
    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(pad, pad, cw - pad * 2, ch - pad * 2);
    ctx.fillStyle = "#64748b";
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText("w₁ (Principal Component 1)", cw / 2, ch - 10);
    ctx.save();
    ctx.translate(12, ch / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("w₂", 0, 0);
    ctx.restore();

    // All enrolled students (muted gray dots)
    ctx.fillStyle = "#94a3b8";
    pts.forEach((p) => {
      if (p.roll === stuA.roll_number || p.roll === stuB.roll_number) return;
      ctx.beginPath();
      ctx.arc(toX(p.x), toY(p.y), 4, 0, Math.PI * 2);
      ctx.fill();
    });

    // Connecting line between Student A and Student B
    ctx.strokeStyle = "#4f46e5";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(toX(ax), toY(ay));
    ctx.lineTo(toX(bx), toY(by));
    ctx.stroke();

    // Student A dot (blue)
    ctx.fillStyle = "#2563eb";
    ctx.beginPath();
    ctx.arc(toX(ax), toY(ay), 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Student B dot (emerald)
    ctx.fillStyle = "#059669";
    ctx.beginPath();
    ctx.arc(toX(bx), toY(by), 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Live morph point w(alpha) (indigo ring)
    const pmx = toX(mx);
    const pmy = toY(my);
    ctx.fillStyle = "#4f46e5";
    ctx.beginPath();
    ctx.arc(pmx, pmy, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Compact A / B tags
    ctx.font = "bold 10px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillStyle = "#1d4ed8";
    ctx.fillText("A", toX(ax) + 8, toY(ay) - 6);
    ctx.fillStyle = "#047857";
    ctx.fillText("B", toX(bx) + 8, toY(by) - 6);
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

    drawFaceCanvas("morph-canvas-a", faceA, w, h);
    drawFaceCanvas("morph-canvas-mix", faceMix, w, h);
    drawFaceCanvas("morph-canvas-b", faceB, w, h);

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
        pill.textContent = `Nearest: ${stuA.roll_number} (A)`;
        pill.className = "rounded-full border border-blue-200 bg-blue-50 px-3 py-1 font-mono-math text-xs font-semibold text-blue-700";
      } else {
        pill.textContent = `Nearest: ${stuB.roll_number} (B)`;
        pill.className = "rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 font-mono-math text-xs font-semibold text-emerald-700";
      }
    }

    renderTop5Weights(basis, wA, wB, wMix);
    renderSubspacePlot(basis, stuA, stuB, wMix);
  }

  function setSelectFallback(selectId, labelText) {
    const sel = document.getElementById(selectId);
    if (!sel) return;
    sel.innerHTML = `<option value="" disabled selected>${escapeText(labelText)}</option>`;
  }

  function hydrateMorphUI(basis) {
    const empty = document.getElementById("morph-empty");
    const emptyText = document.getElementById("morph-empty-text");
    const content = document.getElementById("morph-content");

    if (basis && basis.error) {
      stopMorphPlay();
      setSelectFallback("morph-student-a", "Failed to load — click Reload");
      setSelectFallback("morph-student-b", "Failed to load — click Reload");
      if (empty) empty.classList.remove("hidden");
      if (content) content.classList.add("hidden");
      if (emptyText) emptyText.textContent = `Could not load morph basis: ${basis.error}`;
      return;
    }

    if (!basis || !basis.ready || !Array.isArray(basis.students) || basis.students.length < 2) {
      stopMorphPlay();
      const label = "No grayscale samples loaded";
      if (basis && Array.isArray(basis.students) && basis.students.length === 1) {
        const only = basis.students[0];
        const opt = `<option value="${escapeText(only.roll_number)}">${escapeText(only.name)} (${escapeText(only.roll_number)})</option>`;
        const selA = document.getElementById("morph-student-a");
        const selB = document.getElementById("morph-student-b");
        if (selA) selA.innerHTML = opt;
        if (selB) selB.innerHTML = `<option value="" disabled selected>Need 2nd student</option>`;
      } else {
        setSelectFallback("morph-student-a", label);
        setSelectFallback("morph-student-b", label);
      }
      if (empty) empty.classList.remove("hidden");
      if (content) content.classList.add("hidden");
      const counts =
        basis && (basis.studentCount !== undefined || basis.sampleCount !== undefined)
          ? ` (${basis.studentCount ?? 0} enrolled · ${basis.sampleCount ?? 0} samples)`
          : "";
      if (emptyText) {
        emptyText.textContent = basis && basis.ready === false && basis.reason
          ? `${basis.reason}${counts}`
          : "Enroll at least 2 students to morph in face space.";
      }
      return;
    }

    if (empty) empty.classList.add("hidden");
    if (content) content.classList.remove("hidden");

    const optionsHtml = basis.students
      .map((s) => `<option value="${escapeText(s.roll_number)}">${escapeText(s.name)} (${escapeText(s.roll_number)})</option>`)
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
      const defaultB = basis.students.find((s) => s.roll_number !== (selA ? selA.value : "")) || basis.students[1];
      selB.value = prevB && basis.students.some((s) => s.roll_number === prevB)
        ? prevB
        : defaultB.roll_number;
    }

    const kSlider = document.getElementById("morph-k-slider");
    const inspSlider = document.getElementById("insp-k-slider");
    if (kSlider) {
      const maxK = Math.max(1, Number(basis.kMax || 1));
      kSlider.max = String(maxK);
      const syncedK = inspSlider ? Number(inspSlider.value) : Number(kSlider.value);
      kSlider.value = String(Math.max(1, Math.min(maxK, syncedK || maxK)));
    }

    applyReducedMotionState();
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

    let next = Number(slider.value) + morphDir * dt * 0.35;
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
    applyReducedMotionState();

    window.addEventListener("frs-inspector-basis-ready", (evt) => {
      hydrateMorphUI(evt.detail);
    });

    window.addEventListener("frs-k-changed", (evt) => {
      const k = Number(evt.detail && evt.detail.k);
      const slider = document.getElementById("morph-k-slider");
      if (slider && Number.isFinite(k) && Number(slider.value) !== k) {
        slider.value = String(k);
        renderMorph();
      }
    });

    const existing = getBasis();
    if (existing) hydrateMorphUI(existing);

    // Clean lifecycle: stop animation loops when switching sub-views, dashboard tabs, or signing out
    document.querySelectorAll(".ml-subview-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.getAttribute("data-ml-view") !== "morph") {
          stopMorphPlay();
        }
      });
    });

    document.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.getAttribute("data-tab") !== "math-lab") {
          stopMorphPlay();
        }
      });
    });

    document.getElementById("logout-btn")?.addEventListener("click", stopMorphPlay);
    window.addEventListener("pagehide", stopMorphPlay);
    window.addEventListener("frs-dataset-changed", stopMorphPlay);

    document.getElementById("morph-student-a")?.addEventListener("change", renderMorph);
    document.getElementById("morph-student-b")?.addEventListener("change", renderMorph);

    document.getElementById("morph-k-slider")?.addEventListener("input", () => {
      const slider = document.getElementById("morph-k-slider");
      renderMorph();
      if (slider) {
        window.dispatchEvent(new CustomEvent("frs-k-changed", { detail: { k: Number(slider.value), source: "morph" } }));
      }
    });

    document.getElementById("morph-alpha-slider")?.addEventListener("input", () => {
      stopMorphPlay();
      renderMorph();
    });

    document.querySelectorAll(".morph-render-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        smoothRendering = btn.getAttribute("data-morph-render") === "smooth";
        document.querySelectorAll(".morph-render-btn").forEach((other) => {
          const active = other === btn;
          other.setAttribute("aria-pressed", String(active));
          other.className = active
            ? "morph-render-btn rounded-lg bg-white px-2.5 py-1.5 text-[11px] font-semibold text-indigo-700 shadow-xs transition"
            : "morph-render-btn rounded-lg px-2.5 py-1.5 text-[11px] font-semibold text-slate-600 transition hover:text-slate-900";
        });
        renderMorph();
      });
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
        applyReducedMotionState();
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
