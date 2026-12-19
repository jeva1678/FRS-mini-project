/* FRS (Face Recognition System) — Teacher Dashboard Controller */

(() => {
  "use strict";

  const state = {
    students: [],
    activeThreshold: 2800,
    modelTrained: false,
    enrollStream: null,
    enrollCamStartedAt: 0,
    recogStream: null,
    autoScanTimer: null,
    autoScanBusy: false,
    mathSummary: null,
    reconTimer: null,
    sessionMarked: [],
  };

  const PALETTE = [
    "#2563eb", "#0d9488", "#d97706", "#dc2626", "#7c3aed",
    "#0284c7", "#16a34a", "#db2777", "#ea580c", "#4f46e5",
    "#65a30d", "#0891b2",
  ];

  // -------------------------------------------------------------------------
  // Utilities
  // -------------------------------------------------------------------------

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function toast(message, type = "info") {
    const container = $("#toast-container");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 3600);
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, options);
    if (res.status === 401) {
      window.location.href = "/login";
      throw new Error("Session expired. Redirecting to login...");
    }
    let data = {};
    try {
      data = await res.json();
    } catch {
      data = { error: `Unexpected response (${res.status})` };
    }
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  function showFeedback(el, text, kind = "info") {
    el.textContent = text;
    el.className = `feedback-box ${kind}`;
    el.classList.remove("hidden");
  }

  function captureVideoFrame(videoEl, quality = 0.85) {
    // Standardize EVERY capture (Enroll & Take Attendance) to an unmirrored 640x480 frame
    const TARGET_W = 640;
    const TARGET_H = 480;
    const canvas = $("#capture-canvas");
    canvas.width = TARGET_W;
    canvas.height = TARGET_H;
    const ctx = canvas.getContext("2d");

    const srcW = videoEl.videoWidth || TARGET_W;
    const srcH = videoEl.videoHeight || TARGET_H;
    const srcRatio = srcW / srcH;
    const targetRatio = TARGET_W / TARGET_H;

    let sx = 0, sy = 0, sw = srcW, sh = srcH;
    if (srcRatio > targetRatio) {
      sw = srcH * targetRatio;
      sx = (srcW - sw) / 2;
    } else if (srcRatio < targetRatio) {
      sh = srcW / targetRatio;
      sy = (srcH - sh) / 2;
    }

    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, TARGET_W, TARGET_H);
    ctx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, TARGET_W, TARGET_H);
    return canvas.toDataURL("image/jpeg", quality);
  }

  function stopStream(stream) {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
    }
  }

  // -------------------------------------------------------------------------
  // Navigation (3 Main Tabs: Enroll Student, Take Attendance, Review Attendance)
  // -------------------------------------------------------------------------

  function switchTab(tabName) {
    if (tabName !== "enroll") {
      stopEnrollCamera();
    }
    if (tabName !== "attendance") {
      stopRecogCamera();
    }

    $$(".nav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    $$(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });

    if (tabName === "enroll") {
      loadStudents();
      loadDashboardStats();
    }
    if (tabName === "attendance") {
      loadDashboardStats();
      loadTodaySnapshot();
    }
    if (tabName === "review") {
      loadDashboardStats();
      loadStudents();
      loadAttendance();
      if ($("#math-lab-details")?.open) {
        loadMathLab();
      }
    }
  }

  function bindNavigation() {
    $$(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    $$("[data-go-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.goTab));
    });
  }

  // -------------------------------------------------------------------------
  // Dashboard Stats & Model Status
  // -------------------------------------------------------------------------

  function setModelBadge(trained, modelMeta) {
    state.modelTrained = Boolean(trained);
    const pill = $("#model-status-pill");
    const pillText = $("#model-status-text");
    const trainBadge = $("#train-header-badge");
    if (state.modelTrained) {
      pill.className = "status-pill trained";
      pillText.textContent = "Model Trained";
      trainBadge.className = "badge ok";
      trainBadge.textContent = modelMeta && modelMeta.n_components
        ? `Model Trained · k=${modelMeta.n_components}`
        : "Model Trained";
    } else {
      pill.className = "status-pill untrained";
      pillText.textContent = "Model not trained";
      trainBadge.className = "badge warn";
      trainBadge.textContent = "Not trained";
    }
  }

  async function loadDashboardStats() {
    try {
      const data = await apiJson("/api/dashboard");
      $("#stat-students").textContent = data.total_students;
      $("#stat-images").textContent = data.total_images;
      $("#stat-today").textContent = data.today_present;
      $("#stat-date").textContent = data.today_date;
      $("#today-snapshot-badge").textContent = `${data.today_present} present`;

      const dbBanner = $("#db-warning-banner");
      if (dbBanner) {
        dbBanner.classList.toggle("hidden", Boolean(data.db_configured));
        const dbText = $("#db-warning-text");
        if (dbText && data.db_error) {
          dbText.textContent = data.db_error;
        }
      }

      const isTrained = Boolean((data.trained ?? data.model_loaded) && data.model);
      state.activeThreshold = data.active_threshold || 650;
      setModelBadge(isTrained, data.model);

      if (isTrained) {
        $("#stat-variance").textContent = `${Number(data.model.variance_retained).toFixed(1)}%`;
        $("#stat-components").textContent = `${data.model.n_components} eigenfaces · ${data.model.num_samples} samples`;
        renderTrainSummaryFromState(data.model);
      } else {
        $("#stat-variance").textContent = "—";
        $("#stat-components").textContent = "Train PCA model";
      }

      const range = $("#train-threshold-range");
      if (range) {
        range.value = Math.min(2000, Math.max(150, Math.round(state.activeThreshold)));
        $("#train-threshold-val").textContent = Math.round(state.activeThreshold);
      }

      const manualDate = $("#manual-date-input");
      if (manualDate && !manualDate.value) {
        manualDate.value = data.today_date;
      }
    } catch (err) {
      if (!String(err.message).includes("Session expired")) {
        toast(err.message, "error");
      }
    }
  }

  async function loadTodaySnapshot() {
    try {
      const today = $("#stat-date").textContent;
      const url = today && today !== "—" ? `/api/attendance?date=${encodeURIComponent(today)}` : "/api/attendance";
      const data = await apiJson(url);
      const wrap = $("#today-recent-wrap");
      const presentRows = (data.records || []).filter((r) => r.status === "Present");
      const rows = presentRows.slice(0, 12);
      $("#today-snapshot-badge").textContent = `${presentRows.length} present`;
      if (!rows.length) {
        wrap.innerHTML = `<p class="empty-state">No attendance marked today yet.</p>`;
        return;
      }
      wrap.innerHTML = `
        <table>
          <thead>
            <tr><th>Time</th><th>Roll No</th><th>Name</th><th>Confidence</th><th>Method</th></tr>
          </thead>
          <tbody>
            ${rows
              .map(
                (r) => `
              <tr>
                <td>${escapeHtml(r.time)}</td>
                <td><code>${escapeHtml(r.roll_no)}</code></td>
                <td>${escapeHtml(r.name)}</td>
                <td><span class="badge ok">${Number(r.confidence).toFixed(1)}%</span></td>
                <td>${escapeHtml(r.method)}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
    } catch (err) {
      if (!String(err.message).includes("Session expired")) {
        toast(err.message, "error");
      }
    }
  }

  // -------------------------------------------------------------------------
  // Tab 1: Enroll Student & Train PCA Model
  // -------------------------------------------------------------------------

  async function loadStudents() {
    try {
      const data = await apiJson("/api/students");
      state.students = data.students || [];
      renderStudentsGrid();
      populateStudentSelects();
    } catch (err) {
      if (!String(err.message).includes("Session expired")) {
        toast(err.message, "error");
      }
    }
  }

  function populateStudentSelects() {
    const selects = [$("#capture-student-select"), $("#manual-student-select")].filter(Boolean);
    selects.forEach((select) => {
      const prev = select.value;
      if (!state.students.length) {
        select.innerHTML = `<option value="">— Register a student first —</option>`;
        return;
      }
      select.innerHTML =
        `<option value="">— Select a student —</option>` +
        state.students
          .map(
            (s) =>
              `<option value="${s.id}">${escapeHtml(s.roll_no)} — ${escapeHtml(s.name)} (${s.image_count} imgs)</option>`
          )
          .join("");
      if (prev && state.students.some((s) => String(s.id) === String(prev))) {
        select.value = prev;
      }
    });
  }

  function renderStudentsGrid() {
    const grid = $("#students-grid");
    $("#students-count-badge").textContent = `${state.students.length} student${state.students.length === 1 ? "" : "s"}`;

    if (!state.students.length) {
      grid.innerHTML = `<p class="empty-state">No students registered yet.</p>`;
      return;
    }

    grid.innerHTML = state.students
      .map((s) => {
        const initials = (s.name || "?")
          .split(/\s+/)
          .slice(0, 2)
          .map((p) => p[0] || "")
          .join("")
          .toUpperCase();
        const avatar = s.thumbnail_url
          ? `<img class="student-avatar" src="${escapeHtml(s.thumbnail_url)}" alt="${escapeHtml(s.name)}" />`
          : `<div class="student-avatar">${escapeHtml(initials)}</div>`;
        const meta = s.section_class || [s.department, s.year].filter(Boolean).join(" · ") || "No section set";
        return `
        <div class="student-card">
          <div class="student-card-top">
            ${avatar}
            <div class="student-meta">
              <h4>${escapeHtml(s.name)}</h4>
              <p><code>${escapeHtml(s.roll_no)}</code></p>
              <p>${escapeHtml(meta)}</p>
            </div>
          </div>
          <div class="student-card-footer">
            <span><strong>${s.image_count}</strong> face sample${s.image_count === 1 ? "" : "s"}</span>
            <div style="display:flex;gap:6px;">
              <button class="btn btn-sm btn-secondary" data-select-student="${s.id}">+ Photos</button>
              <button class="btn btn-sm btn-danger" data-delete-student="${s.id}" data-student-name="${escapeHtml(s.name)}">Delete</button>
            </div>
          </div>
        </div>`;
      })
      .join("");

    grid.querySelectorAll("[data-select-student]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#capture-student-select").value = btn.dataset.selectStudent;
        window.scrollTo({ top: 0, behavior: "smooth" });
        toast("Student selected — upload photos or capture with webcam.", "info");
      });
    });

    grid.querySelectorAll("[data-delete-student]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.deleteStudent;
        const name = btn.dataset.studentName;
        if (!confirm(`Delete student "${name}", all their face images, and their attendance records?`)) {
          return;
        }
        try {
          await apiJson(`/api/students/${id}`, { method: "DELETE" });
          toast(`Deleted ${name}. Remember to retrain the PCA model.`, "success");
          await loadStudents();
          await loadDashboardStats();
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });
  }

  function renderCapturedPreviews(saved) {
    const strip = $("#capture-previews");
    strip.innerHTML = (saved || [])
      .slice(0, 16)
      .map((item) => `<img src="${item.preview}" alt="Cropped face" title="${escapeHtml(item.filename)}" />`)
      .join("");
  }

  function bindEnrollTab() {
    $("#student-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        name: $("#input-name").value.trim(),
        roll_no: $("#input-roll").value.trim(),
        section_class: $("#input-section").value.trim(),
      };
      try {
        const data = await apiJson("/api/students", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        toast(`Saved ${data.student.name} (${data.student.roll_no}) — now capture face snapshots!`, "success");
        e.target.reset();
        await loadStudents();
        $("#capture-student-select").value = String(data.student.id);
        await loadDashboardStats();
      } catch (err) {
        toast(err.message, "error");
      }
    });

    $$("[data-capture-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.captureMode;
        $$("[data-capture-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        $("#capture-upload-pane").classList.toggle("hidden", mode !== "upload");
        $("#capture-webcam-pane").classList.toggle("hidden", mode !== "webcam");
        if (mode !== "webcam") stopEnrollCamera();
      });
    });

    $("#student-files-input").addEventListener("change", (e) => {
      const files = Array.from(e.target.files || []);
      $("#selected-files-info").textContent = files.length
        ? `${files.length} file${files.length === 1 ? "" : "s"} selected: ${files.map((f) => f.name).join(", ")}`
        : "No files selected.";
    });

    $("#btn-upload-samples").addEventListener("click", async () => {
      const studentId = $("#capture-student-select").value;
      const files = Array.from($("#student-files-input").files || []);
      const fb = $("#capture-feedback");
      if (!studentId) {
        showFeedback(fb, "Please select a student first.", "error");
        return;
      }
      if (!files.length) {
        showFeedback(fb, "Please choose one or more image files.", "error");
        return;
      }

      const form = new FormData();
      files.forEach((f) => form.append("files", f));
      form.append("allow_fallback", $("#upload-fallback-chk").checked ? "true" : "false");

      try {
        showFeedback(fb, "Detecting faces and saving normalized crops...", "info");
        const data = await apiJson(`/api/students/${studentId}/images`, {
          method: "POST",
          body: form,
        });
        renderCapturedPreviews(data.saved);
        const msg =
          `Saved ${data.saved_count} face sample(s). Total for student: ${data.image_count}.` +
          (data.errors.length ? ` Warnings: ${data.errors.join(" | ")}` : "");
        showFeedback(fb, msg, data.saved_count > 0 ? "success" : "error");
        $("#student-files-input").value = "";
        $("#selected-files-info").textContent = "No files selected.";
        await loadStudents();
        await loadDashboardStats();
      } catch (err) {
        showFeedback(fb, err.message, "error");
      }
    });

    $("#btn-enroll-cam-toggle").addEventListener("click", async () => {
      if (state.enrollStream) {
        stopEnrollCamera();
      } else {
        await startEnrollCamera();
      }
    });

    $("#btn-enroll-capture-faces").addEventListener("click", captureEnrollFaces);

    // PCA training controls
    $("#train-threshold-range").addEventListener("input", (e) => {
      $("#train-threshold-val").textContent = e.target.value;
    });

    $("#btn-save-threshold").addEventListener("click", async () => {
      const val = Number($("#train-threshold-range").value);
      const status = $("#train-status-msg");
      try {
        const res = await apiJson("/api/model/threshold", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ threshold: val }),
        });
        state.activeThreshold = res.threshold;
        showFeedback(status, `Updated Euclidean threshold to ${res.threshold}.`, "success");
        await loadDashboardStats();
      } catch (err) {
        showFeedback(status, err.message, "error");
      }
    });

    $("#btn-train-model").addEventListener("click", async () => {
      const status = $("#train-status-msg");
      const btn = $("#btn-train-model");
      btn.disabled = true;
      showFeedback(status, "Running PCA (SVD) on dataset/ ...", "info");
      try {
        const res = await apiJson("/api/model/train", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            n_components: Number($("#train-k-input").value || 0),
            threshold: Number($("#train-threshold-range").value),
          }),
        });
        if (res.trained) {
          setModelBadge(true, res);
        }
        renderTrainSummaryFull(res);
        showFeedback(
          status,
          `Model Trained with k=${res.n_components} eigenfaces (${res.variance_retained.toFixed(2)}% variance) in ${res.training_time_ms.toFixed(1)} ms.`,
          "success"
        );
        toast("Model Trained and saved to database!", "success");
        state.mathSummary = null;
        await loadDashboardStats();
      } catch (err) {
        showFeedback(status, err.message, "error");
      } finally {
        btn.disabled = false;
      }
    });
  }

  function captureEnrollFrameHD(videoEl) {
    // Capture at native HD webcam resolution and 0.95 JPEG quality for sharp enrollment crops
    const canvas = $("#capture-canvas");
    const w = videoEl.videoWidth || 1280;
    const h = videoEl.videoHeight || 720;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(videoEl, 0, 0, w, h);
    return canvas.toDataURL("image/jpeg", 0.95);
  }

  async function startEnrollCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      state.enrollStream = stream;
      state.enrollCamStartedAt = Date.now();
      const video = $("#enroll-video");
      video.srcObject = stream;
      await video.play().catch(() => {});
      $("#enroll-cam-placeholder").classList.add("hidden");
      $("#btn-enroll-cam-toggle").textContent = "Stop Camera";
      return true;
    } catch (err) {
      toast(`Could not access webcam: ${err.message}`, "error");
      return false;
    }
  }

  function stopEnrollCamera() {
    stopStream(state.enrollStream);
    state.enrollStream = null;
    state.enrollCamStartedAt = 0;
    const video = $("#enroll-video");
    if (video) video.srcObject = null;
    $("#enroll-cam-placeholder").classList.remove("hidden");
    $("#btn-enroll-cam-toggle").textContent = "Start Camera";
  }

  async function captureEnrollFaces() {
    const studentId = $("#capture-student-select").value;
    const fb = $("#capture-feedback");
    const captureBtn = $("#btn-enroll-capture-faces");
    const count = Math.min(15, Math.max(10, Number($("#enroll-snapshot-count").value) || 12));

    if (!studentId) {
      showFeedback(fb, "Please save or select a student before capturing faces.", "error");
      return;
    }

    if (!state.enrollStream) {
      showFeedback(fb, "Starting HD webcam...", "info");
      const started = await startEnrollCamera();
      if (!started) return;
    }

    // Ensure at least 1.5s elapsed after camera start so auto-focus & exposure settle
    const elapsed = Date.now() - (state.enrollCamStartedAt || 0);
    if (elapsed < 1500) {
      const waitMs = 1500 - elapsed;
      showFeedback(fb, "Adjusting camera focus and exposure...", "info");
      await new Promise((r) => setTimeout(r, waitMs));
    }

    const video = $("#enroll-video");
    const progressWrap = $("#capture-progress-wrap");
    const progressLabel = $("#capture-progress-label");
    const progressCount = $("#capture-progress-count");
    const progressBar = $("#capture-progress-bar");

    captureBtn.disabled = true;
    progressWrap.classList.remove("hidden");
    progressLabel.textContent = "Capturing sharp HD snapshots (hold still, gently turn head)...";
    progressCount.textContent = `0 / ${count}`;
    progressBar.style.width = "0%";
    showFeedback(fb, `Capturing ${count} HD snapshots (350ms apart)...`, "info");

    const allSaved = [];
    const allErrors = [];
    let latestCount = 0;

    try {
      // Upload each HD 0.95 frame individually to stay safely below Vercel's 4.5MB body limit
      for (let i = 0; i < count; i += 1) {
        const frameData = captureEnrollFrameHD(video);
        const res = await apiJson(`/api/students/${studentId}/images`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ images: [frameData], allow_fallback: false }),
        });

        if (Array.isArray(res.saved) && res.saved.length) {
          allSaved.push(...res.saved);
          renderCapturedPreviews(allSaved);
        }
        if (Array.isArray(res.errors) && res.errors.length) {
          allErrors.push(...res.errors);
        }
        latestCount = res.image_count ?? latestCount;

        const done = i + 1;
        progressCount.textContent = `${done} / ${count}`;
        progressBar.style.width = `${Math.round((done / count) * 100)}%`;
        progressLabel.textContent = `Saved ${allSaved.length} sharp · ${allErrors.length} skipped (blurry/no face)`;

        if (i < count - 1) {
          await new Promise((r) => setTimeout(r, 350));
        }
      }

      const msg =
        `Saved ${allSaved.length} sharp 100×100 CLAHE face sample(s) to database. Total for student: ${latestCount}.` +
        (allErrors.length ? ` (${allErrors.length} skipped — blurry or no face detected)` : "");
      showFeedback(fb, msg, allSaved.length > 0 ? "success" : "error");
      if (allSaved.length > 0) {
        toast(`Saved ${allSaved.length} sharp face images!`, "success");
      }
      await loadStudents();
      await loadDashboardStats();
    } catch (err) {
      showFeedback(fb, err.message, "error");
    } finally {
      captureBtn.disabled = false;
      progressLabel.textContent = "Done";
    }
  }

  function renderTrainSummaryFromState(modelState) {
    $("#train-summary-body").innerHTML = `
      <div class="matrix-grid">
        <div class="matrix-box"><span>Training Samples (N)</span><strong>${modelState.num_samples}</strong></div>
        <div class="matrix-box"><span>Student Classes</span><strong>${modelState.num_students}</strong></div>
        <div class="matrix-box"><span>Eigenfaces (k)</span><strong>${modelState.n_components}</strong></div>
        <div class="matrix-box"><span>Threshold (L2)</span><strong>${Math.round(modelState.threshold)}</strong></div>
      </div>
      <div style="margin-top:12px;">
        <div style="display:flex;justify-content:space-between;font-size:0.85rem;">
          <span>Variance Retained</span>
          <strong>${Number(modelState.variance_retained).toFixed(2)}%</strong>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width:${Math.min(100, Number(modelState.variance_retained))}%"></div>
        </div>
        <p class="hint-text" style="margin-top:6px;">Last trained: ${escapeHtml(modelState.trained_at)}</p>
      </div>`;
  }

  function renderTrainSummaryFull(res) {
    const s = res.shapes;
    const eigHtml = (res.top_eigenvalues || [])
      .map((e) => `<span class="metric-chip"><strong>${escapeHtml(e.label)}:</strong> ${Number(e.value).toLocaleString()} (${e.variance_pct.toFixed(1)}%)</span>`)
      .join("");
    $("#train-summary-body").innerHTML = `
      <div class="matrix-grid">
        <div class="matrix-box"><span>Data Matrix X</span><strong>${s.data_matrix_X[0]} × ${s.data_matrix_X[1]}</strong></div>
        <div class="matrix-box"><span>Centered Matrix A</span><strong>${s.centered_matrix_A[0]} × ${s.centered_matrix_A[1]}</strong></div>
        <div class="matrix-box"><span>Covariance L = AAᵀ/(N−1)</span><strong>${s.surrogate_covariance_L[0]} × ${s.surrogate_covariance_L[1]}</strong></div>
        <div class="matrix-box"><span>Eigenfaces Vₖ → W</span><strong>${s.eigenfaces_Vk[0]}×${s.eigenfaces_Vk[1]} → ${s.projections_W[0]}×${s.projections_W[1]}</strong></div>
      </div>
      <div style="margin-top:12px;">
        <div style="display:flex;justify-content:space-between;font-size:0.85rem;">
          <span>Total Variance Retained</span>
          <strong>${res.variance_retained.toFixed(2)}%</strong>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width:${Math.min(100, res.variance_retained)}%"></div>
        </div>
        ${eigHtml ? `<div class="metric-strip" style="margin-top:10px;">${eigHtml}</div>` : ""}
        <p class="hint-text" style="margin-top:6px;">
          Students: ${res.num_students} · Time: ${res.training_time_ms.toFixed(1)} ms ·
          Threshold: ${Math.round(res.threshold)} · Full C would be ${s.full_covariance_C[0]}×${s.full_covariance_C[1]}
        </p>
      </div>`;
  }

  // -------------------------------------------------------------------------
  // Tab 2: Take Attendance (Webcam & Upload Recognition)
  // -------------------------------------------------------------------------

  function bindTakeAttendanceTab() {
    $$("[data-recog-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.recogMode;
        $$("[data-recog-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        $("#recog-upload-pane").classList.toggle("hidden", mode !== "upload");
        $("#recog-webcam-pane").classList.toggle("hidden", mode !== "webcam");
        if (mode !== "webcam") stopRecogCamera();
      });
    });

    $("#recog-file-input").addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      $("#recog-file-name").textContent = file ? `Selected: ${file.name}` : "No file selected.";
    });

    $("#btn-run-recog-upload").addEventListener("click", async () => {
      const file = $("#recog-file-input").files?.[0];
      if (!file) {
        toast("Choose an image file first.", "error");
        return;
      }
      const form = new FormData();
      form.append("file", file);
      form.append("metric", $("#recog-metric").value);
      form.append("auto_mark", $("#recog-automark").checked ? "true" : "false");

      try {
        $("#recog-count-badge").textContent = "Processing...";
        const data = await apiJson("/api/recognize", { method: "POST", body: form });
        renderRecognitionResult(data);
        recordSessionAttendance(data.attendance_events || []);
        if ((data.attendance_events || []).length) {
          await loadDashboardStats();
          await loadTodaySnapshot();
        }
      } catch (err) {
        $("#recog-count-badge").textContent = "Error";
        toast(err.message, "error");
      }
    });

    $("#btn-recog-cam-toggle").addEventListener("click", async () => {
      if (state.recogStream) {
        stopRecogCamera();
      } else {
        await startRecogCamera();
      }
    });

    $("#btn-recog-capture").addEventListener("click", runWebcamRecognition);
    $("#btn-recog-auto-toggle").addEventListener("click", toggleAutoScan);
  }

  async function startRecogCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      state.recogStream = stream;
      const video = $("#recog-video");
      video.srcObject = stream;
      await video.play().catch(() => {});
      $("#recog-cam-placeholder").classList.add("hidden");
      $("#btn-recog-cam-toggle").textContent = "Stop Camera";
      $("#btn-recog-capture").disabled = false;
      $("#btn-recog-auto-toggle").disabled = false;
    } catch (err) {
      toast(`Could not access webcam: ${err.message}`, "error");
    }
  }

  function clearRecogOverlay() {
    const canvas = $("#recog-overlay-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function drawDetectionBoxes(detections) {
    const canvas = $("#recog-overlay-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    if (!Array.isArray(detections) || !detections.length) return;

    detections.forEach((det) => {
      const isRecognized = det.status === "recognized";
      const color = isRecognized ? "#16a34a" : "#dc2626";
      // Mirror X coordinate so box aligns with CSS scaleX(-1) selfie video preview
      const drawX = W - (Number(det.x) + Number(det.w));
      const drawY = Number(det.y);
      const boxW = Number(det.w);
      const boxH = Number(det.h);

      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.strokeRect(drawX, drawY, boxW, boxH);

      const pct =
        typeof det.confidence === "number"
          ? Math.round(det.confidence)
          : Math.round(Math.max(0, Math.min(100, (1 - Number(det.distance || 0)) * 100)));
      const label = isRecognized ? `${det.name} (${pct}%)` : `Unknown (${pct}%)`;

      ctx.font = "bold 14px 'Segoe UI', system-ui, sans-serif";
      const textW = ctx.measureText(label).width;
      const tagH = 22;
      const tagY = Math.max(0, drawY - tagH);

      ctx.fillStyle = color;
      ctx.fillRect(drawX, tagY, textW + 12, tagH);

      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, drawX + 6, tagY + 15);
    });
  }

  function recordSessionAttendance(events) {
    if (!Array.isArray(events) || !events.length) return;
    let changed = false;
    events.forEach((ev) => {
      const exists = state.sessionMarked.some((item) => item.roll_no === ev.roll_no);
      if (!exists) {
        state.sessionMarked.unshift({
          roll_no: ev.roll_no,
          name: ev.name,
          time: ev.time || new Date().toLocaleTimeString(),
          already_marked: Boolean(ev.already_marked),
        });
        changed = true;
      }
    });
    if (changed) renderSessionAttendanceList();
  }

  function renderSessionAttendanceList() {
    const container = $("#live-session-list");
    const badge = $("#session-marked-badge");
    if (!container || !badge) return;
    badge.textContent = `${state.sessionMarked.length} marked`;
    if (!state.sessionMarked.length) {
      container.innerHTML = `<p class="empty-state" style="padding:8px 0;">Students marked Present during this session will appear here.</p>`;
      return;
    }
    container.innerHTML = `
      <ul class="session-marked-items">
        ${state.sessionMarked
          .map(
            (s) => `
          <li class="session-marked-item">
            <div>
              <strong>${escapeHtml(s.name)}</strong>
              <code style="margin-left:6px;">${escapeHtml(s.roll_no)}</code>
            </div>
            <div style="display:flex;align-items:center;gap:8px;">
              <span class="hint-text">${escapeHtml(s.time)}</span>
              <span class="badge ${s.already_marked ? "warn" : "ok"}">${s.already_marked ? "Already Present" : "Present"}</span>
            </div>
          </li>`
          )
          .join("")}
      </ul>`;
  }

  function stopRecogCamera() {
    if (state.autoScanTimer) {
      clearInterval(state.autoScanTimer);
      state.autoScanTimer = null;
      $("#btn-recog-auto-toggle").textContent = "Auto Scan: Off";
    }
    stopStream(state.recogStream);
    state.recogStream = null;
    clearRecogOverlay();
    const video = $("#recog-video");
    if (video) video.srcObject = null;
    $("#recog-cam-placeholder").classList.remove("hidden");
    $("#btn-recog-cam-toggle").textContent = "Start Camera";
    $("#btn-recog-capture").disabled = true;
    $("#btn-recog-auto-toggle").disabled = true;
  }

  function toggleAutoScan() {
    if (state.autoScanTimer) {
      clearInterval(state.autoScanTimer);
      state.autoScanTimer = null;
      $("#btn-recog-auto-toggle").textContent = "Auto Scan: Off";
      toast("Auto scan stopped.", "info");
      return;
    }
    $("#btn-recog-auto-toggle").textContent = "Auto Scan: On";
    runWebcamRecognition();
    state.autoScanTimer = setInterval(() => {
      if (!state.autoScanBusy) runWebcamRecognition();
    }, 1800);
  }

  async function runWebcamRecognition() {
    if (!state.recogStream) return;
    state.autoScanBusy = true;
    try {
      const imgData = captureVideoFrame($("#recog-video"));
      const data = await apiJson("/api/recognize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image: imgData,
          metric: $("#recog-metric").value,
          auto_mark: $("#recog-automark").checked,
          method: "webcam",
        }),
      });
      renderRecognitionResult(data);
      drawDetectionBoxes(data.detections || []);
      recordSessionAttendance(data.attendance_events || []);
      if ((data.attendance_events || []).length) {
        await loadDashboardStats();
        await loadTodaySnapshot();
      }
    } catch (err) {
      toast(err.message, "error");
      if (state.autoScanTimer) toggleAutoScan();
    } finally {
      state.autoScanBusy = false;
    }
  }

  function renderRecognitionResult(data) {
    const area = $("#recog-output-area");
    const liveStatus = $("#recog-live-status");
    const detections = Array.isArray(data.detections) ? data.detections : [];
    const faceCount = detections.length || data.faces_detected || 0;
    const status = faceCount === 0
      ? "no_face"
      : data.status || (data.results?.[0]?.matched ? "recognized" : "unknown");
    const msg =
      faceCount === 0
        ? "No faces detected — check lighting or move closer"
        : data.message ||
          (status === "recognized"
            ? `Recognized: ${data.best_match || "Student"}`
            : "Unknown face");

    if (liveStatus) {
      const kind = status === "recognized" ? "success" : status === "unknown" ? "error" : "info";
      showFeedback(liveStatus, msg, kind);
    }

    const recCount = (detections.length ? detections : data.results || []).filter((d) => d.status === "recognized").length;
    $("#recog-count-badge").className =
      status === "recognized" ? "badge ok" : status === "unknown" ? "badge err" : "badge warn";
    $("#recog-count-badge").textContent =
      faceCount === 0
        ? "No faces"
        : `${recCount} / ${faceCount} recognized`;

    if (faceCount === 0) {
      clearRecogOverlay();
      area.innerHTML = `
        <img class="annotated-img" src="${data.annotated_image}" alt="Annotated image" />
        <p class="empty-state">No faces detected — check lighting or move closer.</p>`;
      renderLiveMathView(data);
      return;
    }

    const cards = data.results
      .map((r, idx) => {
        const title = r.matched && r.student
          ? `${escapeHtml(r.student.name)} (${escapeHtml(r.roll_no)})`
          : r.matched
          ? escapeHtml(r.roll_no)
          : "Unknown Face";
        const badgeClass = r.matched ? "ok" : "err";
        const scoreLabel =
          r.metric === "cosine"
            ? `cos sim: ${Number(r.cosine_similarity).toFixed(2)}`
            : `scaled L2: ${Number(r.scaled_l2_distance ?? r.score).toFixed(1)}`;
        const badgeText = r.matched ? `Match · ${scoreLabel}` : `Unknown · ${scoreLabel}`;
        const attNote = r.attendance
          ? r.attendance.already_marked
            ? `<span class="badge warn">Already marked (${escapeHtml(r.attendance.time)})</span>`
            : `<span class="badge ok">Marked (${escapeHtml(r.attendance.time)})</span>`
          : "";

        const candRows = (r.top_candidates || [])
          .map(
            (c) => `
          <tr>
            <td><code>${escapeHtml(c.roll_no)}</code></td>
            <td>${escapeHtml(c.name)}</td>
            <td>${Number(c.cosine_similarity).toFixed(3)}</td>
            <td>${Number(c.scaled_l2_distance ?? c.euclidean_distance).toFixed(1)}</td>
          </tr>`
          )
          .join("");

        return `
        <div class="face-result-card ${r.matched ? "matched" : "unknown"}">
          <div class="face-result-head">
            <strong>Face #${idx + 1}: ${title}</strong>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <span class="badge ${badgeClass}">${badgeText}</span>
              ${attNote}
            </div>
          </div>
          <div class="face-pair">
            <figure>
              <img src="${r.input_face_preview}" alt="Detected face" />
              <figcaption>CLAHE 100×100</figcaption>
            </figure>
            <span class="recon-arrow" style="font-size:1.2rem;">→</span>
            <figure>
              <img src="${r.reconstructed_face_preview}" alt="PCA reconstructed face" />
              <figcaption>PCA x̂</figcaption>
            </figure>
            <div class="metric-strip" style="margin:0;">
              <span class="metric-chip"><strong>Cos Sim:</strong> ${Number(r.cosine_similarity).toFixed(3)}</span>
              <span class="metric-chip"><strong>Scaled L2:</strong> ${Number(r.scaled_l2_distance ?? 0).toFixed(1)}</span>
              <span class="metric-chip"><strong>Raw L2:</strong> ${Number(r.euclidean_distance).toFixed(1)}</span>
              <span class="metric-chip"><strong>MSE:</strong> ${Number(r.reconstruction_mse).toFixed(1)}</span>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Centroid</th><th>Name</th><th>Cos Sim</th><th>Scaled L2</th></tr></thead>
              <tbody>${candRows}</tbody>
            </table>
          </div>
        </div>`;
      })
      .join("");

    area.innerHTML = `<img class="annotated-img" src="${data.annotated_image}" alt="Recognition output" />${cards}`;
    renderLiveMathView(data);
  }

  function renderLiveMathView(data) {
    const container = $("#live-math-view");
    const badge = $("#math-view-badge");
    if (!container || !badge) return;

    const first = (data.results || [])[0];
    if (!first) {
      badge.className = "badge warn";
      badge.textContent = "No face detected";
      container.innerHTML = `<p class="empty-state">No face detected in this frame, so no eigenspace projection could be computed.</p>`;
      return;
    }

    const d = first.matrix_dims || {};
    const labelName = first.matched && first.student ? `${first.student.name} (${first.roll_no})` : (first.matched ? first.roll_no : "Unknown Face");
    badge.className = first.matched ? "badge ok" : "badge err";
    badge.textContent = labelName;

    const eigs = (data.top_eigenvalues || [])
      .map(
        (e) => `
      <tr>
        <td><code>${escapeHtml(e.label)}</code></td>
        <td>${Number(e.value).toLocaleString()}</td>
        <td>${Number(e.variance_pct).toFixed(2)}%</td>
      </tr>`
      )
      .join("");

    const weightsStr = (first.weights_preview || []).map((v) => Number(v).toFixed(1)).join(", ");

    container.innerHTML = `
      <div class="two-col">
        <div>
          <h4 class="sub-card-title">Matrix Dimensions &amp; Transformation</h4>
          <div class="matrix-grid">
            <div class="matrix-box"><span>Grayscale Face Matrix</span><strong>${(d.image_matrix || [100, 100]).join(" × ")}</strong></div>
            <div class="matrix-box"><span>Flattened Vector x</span><strong>${(d.flattened_vector || [1, 10000]).join(" × ")}</strong></div>
            <div class="matrix-box"><span>Data Matrix X</span><strong>${(d.data_matrix_X || [0, 0]).join(" × ")}</strong></div>
            <div class="matrix-box"><span>Covariance L = AAᵀ/(N−1)</span><strong>${(d.surrogate_covariance_L || [0, 0]).join(" × ")}</strong></div>
            <div class="matrix-box"><span>Eigenfaces Basis Vₖ</span><strong>${(d.eigenfaces_Vk || [0, 0]).join(" × ")}</strong></div>
            <div class="matrix-box"><span>Projected Vector w</span><strong>${(d.projection_vector_w || [1, 0]).join(" × ")}</strong></div>
          </div>
          <p class="hint-text" style="margin-top:8px;">
            Full covariance matrix <code>C = AᵀA/(N−1)</code> would be <code>${(d.full_covariance_C || [10000, 10000]).join(" × ")}</code>;
            the Gram trick computes the exact same non-zero eigenvalues from <code>L</code>.
          </p>
          <div class="metric-strip" style="margin-top:8px;">
            <span class="metric-chip"><strong>L2 dist:</strong> ${first.euclidean_distance.toFixed(2)}</span>
            <span class="metric-chip"><strong>Threshold:</strong> ${Number(first.threshold).toFixed(2)}</span>
            <span class="metric-chip"><strong>Recon L2 err:</strong> ${first.reconstruction_l2_error.toFixed(2)}</span>
            <span class="metric-chip"><strong>MSE:</strong> ${first.reconstruction_mse.toFixed(2)}</span>
          </div>
          <p class="hint-text" style="margin-top:8px;">
            <strong>Projection weights (first 8):</strong> <code>w = [${escapeHtml(weightsStr)}]</code>
          </p>
        </div>

        <div>
          <h4 class="sub-card-title">Eigenface Reconstruction &amp; Top Eigenvalues</h4>
          <div class="recon-compare" style="margin-top:8px;margin-bottom:14px;gap:12px;">
            <figure>
              <img src="${first.input_face_preview}" alt="100x100 grayscale input face" style="width:96px;height:96px;" />
              <figcaption>Input <code>x</code> (100×100)</figcaption>
            </figure>
            <figure>
              <img src="${first.mean_face_preview}" alt="Mean face vector" style="width:96px;height:96px;" />
              <figcaption>Mean <code>μ</code></figcaption>
            </figure>
            <figure>
              <img src="${first.reconstructed_face_preview}" alt="Reconstructed Eigenface" style="width:96px;height:96px;" />
              <figcaption>Eigenface <code>x̂</code></figcaption>
            </figure>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Eigenvalue</th><th>Magnitude (λᵢ)</th><th>Variance %</th></tr></thead>
              <tbody>${eigs || `<tr><td colspan="3" class="empty-state">No eigenvalues available</td></tr>`}</tbody>
            </table>
          </div>
        </div>
      </div>`;
  }

  // -------------------------------------------------------------------------
  // Tab 3: Review Attendance & Math Lab
  // -------------------------------------------------------------------------

  function bindReviewTab() {
    $("#attendance-date-filter").addEventListener("change", loadAttendance);
    let rollTimer = null;
    $("#attendance-roll-filter").addEventListener("input", () => {
      clearTimeout(rollTimer);
      rollTimer = setTimeout(loadAttendance, 180);
    });
    $("#btn-clear-date-filter").addEventListener("click", () => {
      $("#attendance-date-filter").value = "";
      $("#attendance-roll-filter").value = "";
      loadAttendance();
    });

    $("#btn-export-csv").addEventListener("click", () => {
      const params = new URLSearchParams();
      const d = $("#attendance-date-filter").value;
      const roll = $("#attendance-roll-filter").value.trim();
      if (d) params.set("date", d);
      if (roll) params.set("roll", roll);
      const qs = params.toString();
      window.location.href = qs ? `/api/attendance/export?${qs}` : "/api/attendance/export";
    });

    $("#manual-attendance-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const studentId = $("#manual-student-select").value;
      if (!studentId) {
        toast("Select a student first.", "error");
        return;
      }
      try {
        const res = await apiJson("/api/attendance", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            student_id: studentId,
            date: $("#manual-date-input").value || null,
            method: "manual",
          }),
        });
        toast(
          res.already_marked ? "Attendance was already marked for that date." : "Attendance marked manually.",
          res.already_marked ? "info" : "success"
        );
        await loadAttendance();
        await loadDashboardStats();
      } catch (err) {
        toast(err.message, "error");
      }
    });

    // Math Lab collapsible panel
    $("#math-lab-details").addEventListener("toggle", (e) => {
      if (e.target.open) {
        loadMathLab();
      }
    });

    $("#btn-refresh-math").addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      $("#math-lab-details").open = true;
      loadMathLab();
    });

    $("#recon-sample-select").addEventListener("change", () => requestReconstruction());
    $("#recon-k-slider").addEventListener("input", (e) => {
      $("#recon-k-val").textContent = e.target.value;
      clearTimeout(state.reconTimer);
      state.reconTimer = setTimeout(() => requestReconstruction(), 90);
    });
  }

  async function loadAttendance() {
    const dateVal = $("#attendance-date-filter").value;
    const rollVal = $("#attendance-roll-filter").value.trim();
    const params = new URLSearchParams();
    if (dateVal) params.set("date", dateVal);
    if (rollVal) params.set("roll", rollVal);
    const qs = params.toString();
    const url = qs ? `/api/attendance?${qs}` : "/api/attendance";

    try {
      const data = await apiJson(url);
      renderAttendanceSheet(data.records || [], dateVal, rollVal);
      renderAttendanceSummary(data.summary || [], data.total_days || 0);
    } catch (err) {
      if (!String(err.message).includes("Session expired")) {
        toast(err.message, "error");
      }
    }
  }

  function renderAttendanceSheet(rows, dateVal, rollVal) {
    const wrap = $("#attendance-table-wrap");
    if (!rows.length) {
      const context = [
        dateVal ? `date ${escapeHtml(dateVal)}` : "",
        rollVal ? `roll/name "${escapeHtml(rollVal)}"` : "",
      ]
        .filter(Boolean)
        .join(" and ");
      wrap.innerHTML = `<p class="empty-state">No attendance records found${context ? ` for ${context}` : ""}. Mark attendance or select a date above.</p>`;
      return;
    }

    wrap.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Date</th>
            <th>Roll Number</th>
            <th>Student Name</th>
            <th>Time Marked</th>
            <th>Status</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((r) => {
              const isPresent = r.status === "Present";
              const statusBadge = isPresent
                ? `<span class="badge ok">Present</span>`
                : `<span class="badge err">Absent</span>`;
              const actionBtn = isPresent
                ? `<button class="btn btn-sm btn-danger" data-del-att="${r.id}">Remove</button>`
                : `<button class="btn btn-sm btn-secondary" data-mark-att-student="${r.student_id}" data-mark-att-date="${escapeHtml(r.date)}">Mark Present</button>`;
              return `
              <tr>
                <td>${escapeHtml(r.date)}</td>
                <td><code>${escapeHtml(r.roll_no)}</code></td>
                <td>${escapeHtml(r.name)}</td>
                <td>${escapeHtml(r.time)}</td>
                <td>${statusBadge}</td>
                <td>${actionBtn}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;

    wrap.querySelectorAll("[data-del-att]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await apiJson(`/api/attendance/${btn.dataset.delAtt}`, { method: "DELETE" });
          toast("Attendance entry removed.", "success");
          await loadAttendance();
          await loadDashboardStats();
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });

    wrap.querySelectorAll("[data-mark-att-student]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await apiJson("/api/attendance", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              student_id: btn.dataset.markAttStudent,
              date: btn.dataset.markAttDate,
              method: "manual",
            }),
          });
          toast("Student marked Present.", "success");
          await loadAttendance();
          await loadDashboardStats();
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });
  }

  function renderAttendanceSummary(summary, totalDays) {
    $("#total-sessions-badge").textContent = `${totalDays} session day${totalDays === 1 ? "" : "s"}`;
    const wrap = $("#attendance-summary-wrap");
    if (!summary.length) {
      wrap.innerHTML = `<p class="empty-state">No enrolled students match the current filter.</p>`;
      return;
    }

    wrap.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Roll Number</th>
            <th>Student Name</th>
            <th>Section / Class</th>
            <th>Present / Total</th>
            <th>Attendance %</th>
          </tr>
        </thead>
        <tbody>
          ${summary
            .map((s) => {
              const pct = Number(s.percentage);
              const badgeCls = pct >= 75 ? "ok" : pct >= 50 ? "warn" : "err";
              const barColor = pct >= 75 ? "#16a34a" : pct >= 50 ? "#d97706" : "#dc2626";
              return `
              <tr>
                <td><code>${escapeHtml(s.roll_no)}</code></td>
                <td>${escapeHtml(s.name)}</td>
                <td>${escapeHtml(s.section_class || "—")}</td>
                <td>${s.present_days} / ${s.total_days}</td>
                <td style="min-width:170px;">
                  <div style="display:flex;align-items:center;gap:8px;">
                    <div class="progress-track" style="margin:0;flex:1;">
                      <div class="progress-fill" style="width:${Math.min(100, pct)}%;background:${barColor};"></div>
                    </div>
                    <span class="badge ${badgeCls}">${pct.toFixed(1)}%</span>
                  </div>
                </td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;
  }

  async function loadMathLab() {
    try {
      const data = await apiJson("/api/math/summary");
      state.mathSummary = data;
      $("#math-empty-state").classList.add("hidden");
      $("#math-content").classList.remove("hidden");

      $("#mean-face-img").src = data.mean_face_image;
      $("#eigenfaces-grid").innerHTML = data.eigenfaces
        .map(
          (ef) => `
        <div class="eigen-tile" title="Eigenface ${ef.label}: ${ef.variance_ratio_pct}% variance">
          <img src="${ef.image}" alt="Eigenface ${ef.label}" />
          <span>${ef.label}</span>
          <small>${ef.variance_ratio_pct.toFixed(1)}%</small>
        </div>`
        )
        .join("");

      drawScreeChart(data.variance_ratio_pct, data.cumulative_variance_pct);
      drawScatterChart(data.projection_points, data.classes, data.class_names || {});

      const sel = $("#recon-sample-select");
      sel.innerHTML = data.sample_files
        .map((f) => `<option value="${escapeHtml(f)}">${escapeHtml(f)}</option>`)
        .join("");
      const slider = $("#recon-k-slider");
      slider.min = "1";
      slider.max = String(data.n_components);
      const initialK = Math.min(data.n_components, Math.max(1, Math.ceil(data.n_components / 2)));
      slider.value = String(initialK);
      $("#recon-k-val").textContent = String(initialK);
      $("#recon-k-max").textContent = String(data.n_components);
      await requestReconstruction();
    } catch {
      $("#math-empty-state").classList.remove("hidden");
      $("#math-content").classList.add("hidden");
    }
  }

  async function requestReconstruction() {
    const sample = $("#recon-sample-select").value;
    const k = Number($("#recon-k-slider").value || 1);
    if (!sample) return;
    try {
      const res = await apiJson("/api/math/reconstruct", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_file: sample, k }),
      });
      $("#recon-orig-img").src = res.original_image;
      $("#recon-out-img").src = res.reconstructed_image;
      $("#recon-metrics").innerHTML = `
        <span class="metric-chip"><strong>k:</strong> ${res.k}/${res.max_k}</span>
        <span class="metric-chip"><strong>Variance:</strong> ${res.variance_retained_pct.toFixed(2)}%</span>
        <span class="metric-chip"><strong>MSE:</strong> ${res.mse.toFixed(2)}</span>
        <span class="metric-chip"><strong>Rel Error:</strong> ${res.relative_error_pct.toFixed(2)}%</span>`;
    } catch (err) {
      if (!String(err.message).includes("Session expired")) {
        toast(err.message, "error");
      }
    }
  }

  function drawScreeChart(ratios, cumulative) {
    const canvas = $("#scree-canvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const pad = { top: 24, right: 44, bottom: 38, left: 46 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, H);

    const n = Math.max(1, ratios.length);
    const maxBar = Math.max(10, ...ratios) * 1.15;

    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#64748b";
    for (let i = 0; i <= 4; i += 1) {
      const y = pad.top + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();

      ctx.textAlign = "left";
      ctx.fillText(`${100 - i * 25}%`, pad.left + plotW + 6, y + 4);

      ctx.textAlign = "right";
      ctx.fillText(`${((maxBar * (4 - i)) / 4).toFixed(0)}%`, pad.left - 6, y + 4);
    }

    const slotW = plotW / n;
    const barW = Math.max(4, slotW * 0.65);
    ratios.forEach((r, i) => {
      const x = pad.left + i * slotW + (slotW - barW) / 2;
      const h = (r / maxBar) * plotH;
      const y = pad.top + plotH - h;
      ctx.fillStyle = "#3b82f6";
      ctx.fillRect(x, y, barW, h);

      if (n <= 20 || i % Math.ceil(n / 12) === 0) {
        ctx.fillStyle = "#475569";
        ctx.textAlign = "center";
        ctx.fillText(`u${i + 1}`, x + barW / 2, pad.top + plotH + 16);
      }
    });

    ctx.strokeStyle = "#0d9488";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    cumulative.forEach((c, i) => {
      const cx = pad.left + i * slotW + slotW / 2;
      const cy = pad.top + plotH - (c / 100) * plotH;
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.stroke();

    cumulative.forEach((c, i) => {
      const cx = pad.left + i * slotW + slotW / 2;
      const cy = pad.top + plotH - (c / 100) * plotH;
      ctx.fillStyle = "#0d9488";
      ctx.beginPath();
      ctx.arc(cx, cy, 3, 0, Math.PI * 2);
      ctx.fill();
    });

    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 11px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Eigenface Variance (bars)", pad.left, 14);
    ctx.fillStyle = "#0f766e";
    ctx.textAlign = "right";
    ctx.fillText("Cumulative % (line)", pad.left + plotW, 14);
  }

  function drawScatterChart(points, classes, classNames) {
    const canvas = $("#scatter-canvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const pad = { top: 24, right: 24, bottom: 40, left: 54 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, H);

    if (!points.length) return;

    const xs = points.map((p) => p.pc1);
    const ys = points.map((p) => p.pc2);
    let minX = Math.min(...xs);
    let maxX = Math.max(...xs);
    let minY = Math.min(...ys);
    let maxY = Math.max(...ys);

    const dx = Math.max(1, (maxX - minX) * 0.14);
    const dy = Math.max(1, (maxY - minY) * 0.14);
    minX -= dx; maxX += dx;
    minY -= dy; maxY += dy;

    const toX = (v) => pad.left + ((v - minX) / (maxX - minX)) * plotW;
    const toY = (v) => pad.top + plotH - ((v - minY) / (maxY - minY)) * plotH;

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);

    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#e2e8f0";
    if (minX < 0 && maxX > 0) {
      const zx = toX(0);
      ctx.beginPath(); ctx.moveTo(zx, pad.top); ctx.lineTo(zx, pad.top + plotH); ctx.stroke();
    }
    if (minY < 0 && maxY > 0) {
      const zy = toY(0);
      ctx.beginPath(); ctx.moveTo(pad.left, zy); ctx.lineTo(pad.left + plotW, zy); ctx.stroke();
    }
    ctx.setLineDash([]);

    const colorMap = {};
    classes.forEach((c, idx) => {
      colorMap[c] = PALETTE[idx % PALETTE.length];
    });

    points.forEach((p) => {
      const px = toX(p.pc1);
      const py = toY(p.pc2);
      ctx.fillStyle = colorMap[p.roll_no] || "#2563eb";
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });

    ctx.fillStyle = "#475569";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Principal Component 1 (PC1)", pad.left + plotW / 2, H - 12);
    ctx.save();
    ctx.translate(16, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Principal Component 2 (PC2)", 0, 0);
    ctx.restore();

    $("#scatter-legend").innerHTML = classes
      .map(
        (roll) => `
      <span class="legend-item">
        <span class="legend-swatch" style="background:${colorMap[roll]}"></span>
        <span>${escapeHtml(classNames[roll] || roll)} (<code>${escapeHtml(roll)}</code>)</span>
      </span>`
      )
      .join("");
  }

  // -------------------------------------------------------------------------
  // Init
  // -------------------------------------------------------------------------

  document.addEventListener("DOMContentLoaded", () => {
    bindNavigation();
    bindEnrollTab();
    bindTakeAttendanceTab();
    bindReviewTab();
    loadDashboardStats();
    loadStudents();
  });
})();
