/**
 * FRS — Math Lab Step-by-Step Matrix Inspector (Pure JS Canvas + Live PCA Basis)
 */
(function () {
  if (typeof window === "undefined") return;

  let basisData = null;
  let basisLoading = null;
  let activeView = "overview";
  let currentStep = 1;
  let walkTimer = null;

  const prefersReducedMotion = () =>
    Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  function escapeText(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderGrayscaleCanvas(canvasId, vec, w, h) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !Array.isArray(vec) || vec.length !== w * h) return;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(w, h);
    for (let i = 0; i < vec.length; i++) {
      const v = Math.max(0, Math.min(255, Math.round(vec[i])));
      const p = i * 4;
      img.data[p] = v;
      img.data[p + 1] = v;
      img.data[p + 2] = v;
      img.data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  function renderDivergenceCanvas(canvasId, phi, w, h) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !Array.isArray(phi) || phi.length !== w * h) return;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(w, h);
    let maxAbs = 1;
    for (let i = 0; i < phi.length; i++) {
      const a = Math.abs(phi[i]);
      if (a > maxAbs) maxAbs = a;
    }
    for (let i = 0; i < phi.length; i++) {
      const t = Math.max(-1, Math.min(1, phi[i] / maxAbs));
      let r = 255, g = 255, b = 255;
      if (t > 0) {
        // Positive -> Crimson (#dc2626)
        r = Math.round(255 - t * 35);
        g = Math.round(255 - t * 217);
        b = Math.round(255 - t * 217);
      } else if (t < 0) {
        // Negative -> Blue (#2563eb)
        const u = -t;
        r = Math.round(255 - u * 218);
        g = Math.round(255 - u * 156);
        b = Math.round(255 - u * 20);
      }
      const p = i * 4;
      img.data[p] = r;
      img.data[p + 1] = g;
      img.data[p + 2] = b;
      img.data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  function renderVectorStripCanvas(canvasId, vec) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !Array.isArray(vec) || vec.length === 0) return;
    const h = 256;
    canvas.width = 28;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    for (let y = 0; y < h; y++) {
      const idx = Math.min(vec.length - 1, Math.floor((y / h) * vec.length));
      const v = Math.max(0, Math.min(255, Math.round(vec[idx])));
      ctx.fillStyle = `rgb(${v},${v},${v})`;
      ctx.fillRect(0, y, 28, 1);
    }
  }

  function stopWalkthrough() {
    if (walkTimer) {
      clearInterval(walkTimer);
      walkTimer = null;
    }
    const label = document.getElementById("insp-play-label");
    if (label) label.textContent = "Play Walkthrough";
  }

  function updateStepperUI() {
    document.querySelectorAll(".insp-step-btn").forEach((btn) => {
      const step = Number(btn.getAttribute("data-insp-step"));
      const active = step === currentStep;
      btn.className = active
        ? "insp-step-btn rounded-xl border border-indigo-600 bg-indigo-50 px-3 py-2 text-left text-xs text-indigo-800 ring-1 ring-indigo-600/20 transition"
        : "insp-step-btn rounded-xl border border-slate-200 bg-white px-3 py-2 text-left text-xs text-slate-600 transition hover:border-slate-300 hover:bg-slate-50";
    });
    document.querySelectorAll(".insp-stage-panel").forEach((panel) => {
      panel.classList.toggle("hidden", Number(panel.getAttribute("data-insp-panel")) !== currentStep);
    });
    const prevBtn = document.getElementById("insp-prev-btn");
    const nextBtn = document.getElementById("insp-next-btn");
    if (prevBtn) prevBtn.disabled = currentStep <= 1;
    if (nextBtn) nextBtn.disabled = currentStep >= 6;
  }

  function getSelectedStudent() {
    if (!basisData?.students?.length) return null;
    const sel = document.getElementById("insp-student-select");
    const roll = String(sel?.value || "").trim().toUpperCase();
    return basisData.students.find((s) => s.roll_number === roll) || basisData.students[0];
  }

  function getK() {
    const slider = document.getElementById("insp-k-slider");
    const maxK = Number(basisData?.kMax || 1);
    const val = Math.max(1, Math.min(maxK, Number(slider?.value || 1)));
    const badge = document.getElementById("insp-k-badge");
    if (badge) badge.textContent = `k = ${val}`;
    return val;
  }

  function renderAllStages() {
    if (!basisData?.ready) return;
    const stu = getSelectedStudent();
    if (!stu) return;

    const [h, w] = basisData.shape;
    const [origH, origW] = basisData.sourceShape || basisData.shape;
    const D = basisData.D;
    const k = getK();
    const x = stu.representativeSample;
    const mu = basisData.mu;
    const phi = x.map((val, i) => val - mu[i]);

    // Stage 1: Image Matrix I + 8x8 Patch
    renderGrayscaleCanvas("insp-s1-canvas", x, w, h);
    const cap = document.getElementById("insp-s1-caption");
    if (cap) cap.textContent = `${w}×${h} (from ${origW}×${origH})`;
    const badges = document.getElementById("insp-s1-badges");
    if (badges) {
      const st = stu.sampleStats || {};
      badges.innerHTML = `
        <span class="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-slate-700">${w}×${h}</span>
        <span class="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-slate-700">min ${st.min} / max ${st.max}</span>
        <span class="rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 text-indigo-700">mean ${st.mean}</span>
      `;
    }
    const patchEl = document.getElementById("insp-s1-patch");
    const cellInfo = document.getElementById("insp-s1-cell");
    if (patchEl && Array.isArray(stu.sampleMatrixPatch)) {
      patchEl.innerHTML = "";
      stu.sampleMatrixPatch.forEach((row, rIdx) => {
        row.forEach((val, cIdx) => {
          const cell = document.createElement("button");
          cell.type = "button";
          const dark = val < 120;
          cell.style.backgroundColor = `rgb(${val},${val},${val})`;
          cell.className = `rounded px-1 py-1.5 text-center font-semibold ${dark ? "text-white" : "text-slate-900"}`;
          cell.textContent = String(val);
          const show = () => {
            if (cellInfo) cellInfo.textContent = `(${rIdx}, ${cIdx}) = ${val}`;
          };
          cell.addEventListener("mouseenter", show);
          cell.addEventListener("click", show);
          patchEl.appendChild(cell);
        });
      });
    }

    // Stage 2: Column Vector x
    renderVectorStripCanvas("insp-s2-strip", x);
    const normEl = document.getElementById("insp-s2-norm");
    if (normEl) normEl.textContent = `‖x‖₂ = ${stu.sampleStats?.l2Norm ?? "—"}`;
    const dimEl = document.getElementById("insp-s2-dim");
    if (dimEl) dimEl.textContent = `x ∈ ℝ${D}`;
    const entriesEl = document.getElementById("insp-s2-entries");
    if (entriesEl) {
      const head = x.slice(0, 8).map((v, i) => `<div><span class="text-slate-400">x[${i}]</span> = <span class="font-semibold">${v.toFixed(1)}</span></div>`);
      const tail = x.slice(-4).map((v, i) => `<div><span class="text-slate-400">x[${D - 4 + i}]</span> = <span class="font-semibold">${v.toFixed(1)}</span></div>`);
      entriesEl.innerHTML = `${head.join("")}<div class="py-1 text-slate-400">⋮ (${D - 12} entries) ⋮</div>${tail.join("")}`;
    }

    // Stage 3: Mean-Centered phi = x - mu
    renderGrayscaleCanvas("insp-s3-x", x, w, h);
    renderGrayscaleCanvas("insp-s3-mu", mu, w, h);
    renderDivergenceCanvas("insp-s3-phi", phi, w, h);

    // Stage 4: Turk-Pentland Trick
    const tp = basisData.turkPentland || {};
    const redEl = document.getElementById("insp-s4-reduction");
    if (redEl) redEl.textContent = `${Number(tp.reductionFactor || 0).toLocaleString()}× smaller`;
    const fd = document.getElementById("insp-s4-full-dim");
    if (fd) fd.textContent = `${tp.fullCovDim?.[0]}×${tp.fullCovDim?.[1]}`;
    const fc = document.getElementById("insp-s4-full-count");
    if (fc) fc.textContent = `${Number(tp.fullCovElements || 0).toLocaleString()} elements`;
    const gd = document.getElementById("insp-s4-gram-dim");
    if (gd) gd.textContent = `${tp.gramDim?.[0]}×${tp.gramDim?.[1]}`;
    const gc = document.getElementById("insp-s4-gram-count");
    if (gc) gc.textContent = `${Number(tp.gramElements || 0).toLocaleString()} elements`;
    const gp = basisData.gramMatrixPreview || {};
    const truncEl = document.getElementById("insp-s4-trunc");
    if (truncEl) truncEl.textContent = gp.isTruncated ? `Showing top-left ${gp.size}×${gp.size} of ${gp.fullSize}×${gp.fullSize}` : `Full ${gp.size}×${gp.size} matrix`;
    const gramWrap = document.getElementById("insp-s4-gram-wrap");
    if (gramWrap && Array.isArray(gp.matrix)) {
      let maxAbsG = 1;
      gp.matrix.forEach((row) => row.forEach((v) => { if (Math.abs(v) > maxAbsG) maxAbsG = Math.abs(v); }));
      const rowsHtml = gp.matrix
        .map((row) => `<tr>${row.map((v) => {
          const alpha = Math.min(0.85, Math.abs(v) / maxAbsG);
          const bg = v >= 0 ? `rgba(79,70,229,${alpha.toFixed(2)})` : `rgba(220,38,38,${alpha.toFixed(2)})`;
          const textCls = alpha > 0.45 ? "text-white" : "text-slate-800";
          return `<td class="px-1.5 py-1 text-right font-mono-math text-[10px] ${textCls}" style="background:${bg}">${v.toFixed(0)}</td>`;
        }).join("")}</tr>`)
        .join("");
      gramWrap.innerHTML = `<table class="w-full border-collapse">${rowsHtml}</table>`;
    }

    // Stage 5: Projection w = U_k^T (x - mu) & Live JS Reconstruction
    const weights = stu.representativeWeights.slice(0, k);
    const recon = mu.slice();
    for (let j = 0; j < k; j++) {
      const wj = weights[j];
      const ef = basisData.eigenfaces[j];
      if (!ef) continue;
      for (let i = 0; i < D; i++) {
        recon[i] += wj * ef[i];
      }
    }
    let sqErr = 0;
    for (let i = 0; i < D; i++) {
      const diff = x[i] - Math.max(0, Math.min(255, recon[i]));
      sqErr += diff * diff;
    }
    const mse = sqErr / D;
    const rmse = Math.sqrt(mse);
    const cumVar = ((basisData.cumulativeVariance?.[k - 1] ?? 0) * 100).toFixed(1);

    const s5Metrics = document.getElementById("insp-s5-metrics");
    if (s5Metrics) {
      s5Metrics.innerHTML = `
        <span class="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 font-semibold text-emerald-700">Var ${cumVar}%</span>
        <span class="rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 font-semibold text-amber-700">MSE ${mse.toFixed(1)}</span>
        <span class="rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 font-semibold text-indigo-700">RMSE ${rmse.toFixed(2)}</span>
      `;
    }
    renderGrayscaleCanvas("insp-s5-orig", x, w, h);
    renderGrayscaleCanvas("insp-s5-recon", recon, w, h);

    const weightsEl = document.getElementById("insp-s5-weights");
    if (weightsEl) {
      let maxW = 1;
      weights.forEach((val) => { if (Math.abs(val) > maxW) maxW = Math.abs(val); });
      weightsEl.innerHTML = weights
        .map((val, i) => {
          const pct = Math.max(2, Math.round((Math.abs(val) / maxW) * 100));
          const isPos = val >= 0;
          return `
            <div class="flex items-center gap-2">
              <span class="w-8 shrink-0 text-slate-500">w${i + 1}</span>
              <div class="h-3 flex-1 overflow-hidden rounded bg-slate-200">
                <div class="h-full ${isPos ? "bg-indigo-600" : "bg-rose-500"}" style="width:${pct}%"></div>
              </div>
              <span class="w-20 shrink-0 text-right font-semibold ${isPos ? "text-indigo-700" : "text-rose-700"}">${val >= 0 ? "+" : ""}${val.toFixed(1)}</span>
            </div>`;
        })
        .join("");
    }

    // Stage 6: Distance Bar Race
    const rows = basisData.students.map((other) => {
      const ow = other.meanWeights.slice(0, k);
      let sumSq = 0, dot = 0, n1 = 0, n2 = 0;
      for (let i = 0; i < k; i++) {
        const a = weights[i] || 0;
        const b = ow[i] || 0;
        const diff = a - b;
        sumSq += diff * diff;
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
      }
      const dist = Math.sqrt(sumSq);
      const cos = n1 > 0 && n2 > 0 ? dot / (Math.sqrt(n1) * Math.sqrt(n2)) : 0;
      return {
        roll: other.roll_number,
        name: other.name,
        dist,
        cos,
        isSelf: other.roll_number === stu.roll_number,
      };
    });
    rows.sort((a, b) => a.dist - b.dist);
    const maxDist = Math.max(1, ...rows.map((r) => r.dist));
    const barsEl = document.getElementById("insp-s6-bars");
    if (barsEl) {
      barsEl.innerHTML = rows
        .map((r) => {
          const pct = Math.max(4, Math.round((r.dist / maxDist) * 100));
          const barCls = r.isSelf ? "bg-emerald-600" : "bg-slate-400";
          const tag = r.isSelf
            ? `<span class="ml-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-mono-math text-[10px] font-semibold text-emerald-700">self (representative sample vs class mean)</span>`
            : "";
          return `
            <div class="rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5">
              <div class="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div class="font-semibold text-slate-900">
                  <span class="font-mono-math text-indigo-700">${escapeText(r.roll)}</span> · ${escapeText(r.name)}${tag}
                </div>
                <div class="font-mono-math text-[11px] font-semibold text-slate-700">
                  d = ${r.dist.toFixed(1)} · cos = ${r.cos.toFixed(3)}
                </div>
              </div>
              <div class="h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div class="h-full transition-all duration-300 ${barCls}" style="width:${pct}%"></div>
              </div>
            </div>`;
        })
        .join("");
    }
  }

  function collectBrowserDatasetFallback() {
    const bundle = (typeof window.loadSyncBundle === "function" ? window.loadSyncBundle() : null) || {};
    const students = Array.isArray(bundle.students) ? bundle.students : [];
    const dataset = {};

    if (bundle.dataset && typeof bundle.dataset === "object") {
      Object.entries(bundle.dataset).forEach(([rawRoll, arr]) => {
        const roll = String(rawRoll || "").trim().toUpperCase();
        if (!roll || !Array.isArray(arr)) return;
        const clean = arr.filter((x) => typeof x === "string" && x.trim().length > 0);
        if (clean.length > 0) dataset[roll] = clean;
      });
    }

    students.forEach((s) => {
      if (!s || typeof s !== "object") return;
      const roll = String(s.roll_no || s.roll_number || "").trim().toUpperCase();
      if (!roll) return;
      if (!dataset[roll] || dataset[roll].length === 0) {
        const candidates = s.samples || s.face_samples || s.images || s.thumbnails;
        if (Array.isArray(candidates)) {
          const clean = candidates.filter((x) => typeof x === "string" && x.trim().length > 0);
          if (clean.length > 0) dataset[roll] = clean;
        } else {
          const single = s.thumbnail || s.dataUrl;
          if (typeof single === "string" && single.trim().length > 0) {
            dataset[roll] = [single.trim()];
          }
        }
      }
    });

    const totalSamples = Object.values(dataset).reduce((acc, arr) => acc + arr.length, 0);
    return { students, dataset, totalSamples };
  }

  function setSelectFallback(selectId, labelText) {
    const sel = document.getElementById(selectId);
    if (!sel) return;
    sel.innerHTML = `<option value="" disabled selected>${escapeText(labelText)}</option>`;
  }

  async function ensureBasisLoaded(force = false) {
    if (basisData && !force) return basisData;
    if (basisLoading && !force) return basisLoading;

    const emptyText = document.getElementById("insp-empty-text");
    if (emptyText) emptyText.textContent = "Loading real enrolled PCA basis…";
    if (force) {
      setSelectFallback("insp-student-select", "Loading students…");
    }

    basisLoading = (async () => {
      try {
        if (force && window.frsCloud && typeof window.frsCloud.loadAllFromCloud === "function") {
          await window.frsCloud.loadAllFromCloud();
        }
        if (typeof window.syncModelToBackendIfNeeded === "function") {
          await window.syncModelToBackendIfNeeded();
        }

        const res = await fetch("/api/math-lab/inspector-basis", {
          credentials: "same-origin",
          headers: { Accept: "application/json" },
        });
        if (!res.ok) {
          let errMsg = `HTTP ${res.status}`;
          try {
            const errJson = await res.json();
            if (errJson && errJson.error) errMsg = `HTTP ${res.status}: ${errJson.error}`;
          } catch (_) {}
          throw new Error(errMsg);
        }

        let data = await res.json();

        // Cold-start fallback: if /tmp was empty, POST browser/Firestore samples directly
        if (!data || !data.ready) {
          let fallback = collectBrowserDatasetFallback();
          if (fallback.totalSamples < 2 && window.frsCloud && typeof window.frsCloud.loadAllFromCloud === "function") {
            await window.frsCloud.loadAllFromCloud();
            fallback = collectBrowserDatasetFallback();
          }
          if (fallback.totalSamples >= 2 || fallback.students.length > 0) {
            const postRes = await fetch("/api/math-lab/inspector-basis", {
              method: "POST",
              credentials: "same-origin",
              headers: {
                "Content-Type": "application/json",
                Accept: "application/json",
              },
              body: JSON.stringify({
                students: fallback.students.map((s) => ({
                  roll_no: String(s.roll_no || s.roll_number || "").trim().toUpperCase(),
                  name: s.name || "",
                  department: s.department || "Mathematics",
                })),
                dataset: fallback.dataset,
              }),
            });
            if (!postRes.ok) {
              let errMsg = `HTTP ${postRes.status}`;
              try {
                const errJson = await postRes.json();
                if (errJson && errJson.error) errMsg = `HTTP ${postRes.status}: ${errJson.error}`;
              } catch (_) {}
              throw new Error(errMsg);
            }
            data = await postRes.json();
          }
        }

        basisData = data;
        window.dispatchEvent(new CustomEvent("frs-inspector-basis-ready", { detail: data }));
        hydrateInspectorUI();
        return data;
      } catch (err) {
        const message = err && err.message ? err.message : "Network error loading PCA basis";
        basisData = { ready: false, error: message, reason: message };
        setSelectFallback("insp-student-select", "Failed to load — click Reload");
        const empty = document.getElementById("insp-empty");
        const wrap = document.getElementById("insp-stages-wrap");
        if (empty) empty.classList.remove("hidden");
        if (wrap) wrap.classList.add("hidden");
        if (emptyText) emptyText.textContent = `Could not load inspector basis: ${message}`;
        window.dispatchEvent(new CustomEvent("frs-inspector-basis-ready", { detail: basisData }));
        return null;
      } finally {
        basisLoading = null;
      }
    })();

    return basisLoading;
  }

  function hydrateInspectorUI() {
    const empty = document.getElementById("insp-empty");
    const emptyText = document.getElementById("insp-empty-text");
    const wrap = document.getElementById("insp-stages-wrap");
    if (!basisData || !basisData.ready) {
      empty?.classList.remove("hidden");
      wrap?.classList.add("hidden");
      if (basisData && basisData.error) {
        setSelectFallback("insp-student-select", "Failed to load — click Reload");
        if (emptyText) emptyText.textContent = `Could not load inspector basis: ${basisData.error}`;
      } else {
        setSelectFallback("insp-student-select", "No grayscale samples loaded");
        const counts =
          basisData && (basisData.studentCount !== undefined || basisData.sampleCount !== undefined)
            ? ` (${basisData.studentCount ?? 0} enrolled · ${basisData.sampleCount ?? 0} samples)`
            : "";
        if (emptyText) {
          emptyText.textContent = `${basisData?.reason || "Enroll at least 2 face samples to launch the Matrix Inspector."}${counts}`;
        }
      }
      return;
    }
    empty?.classList.add("hidden");
    wrap?.classList.remove("hidden");

    const sel = document.getElementById("insp-student-select");
    if (sel) {
      const prev = sel.value;
      sel.innerHTML = basisData.students
        .map((s) => `<option value="${escapeText(s.roll_number)}">${escapeText(s.name)} (${escapeText(s.roll_number)})</option>`)
        .join("");
      if (prev && basisData.students.some((s) => s.roll_number === prev)) {
        sel.value = prev;
      } else if (basisData.students.length > 0) {
        sel.value = basisData.students[0].roll_number;
      }
    }

    const slider = document.getElementById("insp-k-slider");
    if (slider) {
      const maxK = Math.max(1, Number(basisData.kMax || 1));
      slider.max = String(maxK);
      const clamped = Math.max(1, Math.min(maxK, Number(slider.value || maxK)));
      slider.value = String(clamped);
    }

    getK();
    updateStepperUI();
    renderAllStages();
  }

  function switchMathLabView(view) {
    activeView = view;
    if (view !== "inspector") stopWalkthrough();

    document.querySelectorAll(".ml-subview-btn").forEach((btn) => {
      const active = btn.getAttribute("data-ml-view") === view;
      btn.setAttribute("aria-selected", String(active));
      btn.className = active
        ? "ml-subview-btn rounded-lg bg-gradient-to-r from-blue-700 to-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm transition"
        : "ml-subview-btn rounded-lg px-3.5 py-1.5 text-xs font-semibold text-slate-600 transition hover:text-slate-900";
    });

    document.getElementById("ml-view-overview")?.classList.toggle("hidden", view !== "overview");
    document.getElementById("ml-view-inspector")?.classList.toggle("hidden", view !== "inspector");
    document.getElementById("ml-view-morph")?.classList.toggle("hidden", view !== "morph");

    if (view === "inspector" || view === "morph") {
      ensureBasisLoaded(false);
    }
  }

  window.frsMathLab = {
    getBasis: () => basisData,
    ensureBasisLoaded,
    renderGrayscaleCanvas,
    stopWalkthrough,
  };

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".ml-subview-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchMathLabView(btn.getAttribute("data-ml-view")));
    });

    document.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.getAttribute("data-tab") !== "math-lab") {
          stopWalkthrough();
        }
      });
    });

    document.getElementById("logout-btn")?.addEventListener("click", stopWalkthrough);
    window.addEventListener("pagehide", stopWalkthrough);

    window.addEventListener("frs-dataset-changed", () => {
      stopWalkthrough();
      basisData = null;
      if (activeView === "inspector" || activeView === "morph") {
        ensureBasisLoaded(true);
      }
    });

    window.addEventListener("frs-k-changed", (evt) => {
      const k = Number(evt.detail && evt.detail.k);
      const slider = document.getElementById("insp-k-slider");
      if (slider && Number.isFinite(k) && Number(slider.value) !== k) {
        slider.value = String(k);
        renderAllStages();
      }
    });

    document.querySelectorAll(".insp-step-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopWalkthrough();
        currentStep = Number(btn.getAttribute("data-insp-step")) || 1;
        updateStepperUI();
      });
    });

    document.getElementById("insp-prev-btn")?.addEventListener("click", () => {
      stopWalkthrough();
      currentStep = Math.max(1, currentStep - 1);
      updateStepperUI();
    });

    document.getElementById("insp-next-btn")?.addEventListener("click", () => {
      stopWalkthrough();
      currentStep = Math.min(6, currentStep + 1);
      updateStepperUI();
    });

    document.getElementById("insp-play-btn")?.addEventListener("click", () => {
      if (prefersReducedMotion()) {
        if (typeof window.showToast === "function") {
          window.showToast("Auto-advance disabled (prefers-reduced-motion).", "info");
        }
        return;
      }
      if (walkTimer) {
        stopWalkthrough();
        return;
      }
      const label = document.getElementById("insp-play-label");
      if (label) label.textContent = "Pause Walkthrough";
      walkTimer = setInterval(() => {
        currentStep = currentStep >= 6 ? 1 : currentStep + 1;
        updateStepperUI();
      }, 2500);
    });

    document.getElementById("insp-student-select")?.addEventListener("change", renderAllStages);
    document.getElementById("insp-k-slider")?.addEventListener("input", () => {
      renderAllStages();
      const slider = document.getElementById("insp-k-slider");
      if (slider) {
        window.dispatchEvent(new CustomEvent("frs-k-changed", { detail: { k: Number(slider.value), source: "inspector" } }));
      }
    });
    document.getElementById("insp-refresh-btn")?.addEventListener("click", () => ensureBasisLoaded(true));
  });
})();
