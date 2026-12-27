/**
 * FRS — Teacher Dashboard controller
 * Manages sidebar navigation, Enroll Student (Haar Cascade + 20-sample capture +
 * auto PCA retrain), Take Attendance, Review Attendance, and Math Lab (Eigenfaces).
 */

const TOTAL_ENROLL_SAMPLES = 15;
const MAX_DESCRIPTORS_PER_STUDENT = 30;
const INCREMENTAL_SAMPLE_COUNT = 4;
const EMBEDDINGS_STORAGE_KEY = "frs_embeddings_v1";

// 128-D Embedding Matching Thresholds (tunable 0.42–0.54 via Advanced slider)
let EMBEDDING_DISTANCE_THRESHOLD = 0.48;
const EMBEDDING_COSINE_MIN = 0.80;
const EMBEDDING_MARGIN_MIN = 0.06;

const TAB_META = {
  enroll: {
    code: "01 // ENROLLMENT",
    title: "Enroll Student",
    subtitle: "Capture 15 multi-pose face samples & 128-D embeddings, then auto-retrain PCA",
  },
  attendance: {
    code: "02 // LIVE RECOGNITION",
    title: "Take Attendance",
    subtitle: "Live webcam preview and today's attendance verification log",
  },
  review: {
    code: "03 // SINGLE-DAY LEDGER",
    title: "Review Attendance",
    subtitle: "Filter, inspect, and export historical attendance records",
  },
  "math-lab": {
    code: "04 // EIGENFACES LAB",
    title: "Math Lab (Eigenfaces)",
    subtitle: "PCA / SVD formulation, hyperparameters, and math-stack diagnostics",
  },
};

const ACTIVE_NAV_CLASS =
  "sidebar-tab flex w-full items-center gap-3 rounded-xl bg-gradient-to-r from-blue-700 to-indigo-600 px-3 py-2 text-left text-sm font-semibold text-white shadow-sm shadow-blue-950/40 transition md:px-3.5 md:py-2.5";
const INACTIVE_NAV_CLASS =
  "sidebar-tab flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left text-sm font-medium text-slate-300 transition hover:bg-white/5 hover:text-white md:px-3.5 md:py-2.5";

let lastReviewRecords = [];

// Attendance live session state
let attendanceCameraStream = null;
let attendanceSessionToken = null;
let attendanceLoopTimer = null;
let isRecognizing = false;
let recognitionSeq = 0;
let currentMatchedStudent = null;
let recognitionHistory = [];
let lastConfirmedFace = null;
let lastFaceCenterX = null;
let sessionEventCount = 0;
const seenAlreadyMarked = new Set();

// Enroll webcam state
let enrollCameraStream = null;
let enrollDetectTimer = null;
let enrollDetectBusy = false;
let isEnrolling = false;

// Math Lab interactive state
let labSourceMatrix = null;
let labGridCells = [];

let isSigningOut = false;

function showToast(message, type = "success") {
  if (isSigningOut) return;
  const container = document.getElementById("toast-container");
  if (!container) return;

  const isError = type === "error";
  const toast = document.createElement("div");
  toast.className = isError
    ? "pointer-events-auto flex items-center gap-2.5 rounded-xl border border-rose-200 bg-white px-4 py-3 text-sm font-medium text-rose-700 shadow-lg"
    : "pointer-events-auto flex items-center gap-2.5 rounded-xl border border-emerald-200 bg-white px-4 py-3 text-sm font-medium text-emerald-700 shadow-lg";

  const dot = document.createElement("span");
  dot.className = isError
    ? "h-2 w-2 shrink-0 rounded-full bg-rose-500"
    : "h-2 w-2 shrink-0 rounded-full bg-emerald-500";
  const text = document.createElement("span");
  text.textContent = message;

  toast.appendChild(dot);
  toast.appendChild(text);
  container.appendChild(toast);
  setTimeout(() => toast.remove(), 4000);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function apiFetch(url, options = {}) {
  const response = await fetch(url, {
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (response.status === 401) {
    if (!isSigningOut) {
      window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
    }
    throw new Error("Authentication required");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status})`);
  }
  return data;
}

// ---------------------------------------------------------------------------
// Sidebar & Tab Switching
// ---------------------------------------------------------------------------

const sidebar = document.getElementById("sidebar");
const backdrop = document.getElementById("sidebar-backdrop");

function closeSidebar() {
  sidebar?.classList.add("-translate-x-full");
  backdrop?.classList.add("hidden");
}

function toggleSidebar() {
  const isClosed = sidebar?.classList.contains("-translate-x-full");
  if (isClosed) {
    sidebar?.classList.remove("-translate-x-full");
    backdrop?.classList.remove("hidden");
  } else {
    closeSidebar();
  }
}

document.getElementById("open-sidebar-btn")?.addEventListener("click", toggleSidebar);
document.getElementById("close-sidebar-btn")?.addEventListener("click", closeSidebar);
backdrop?.addEventListener("click", closeSidebar);
const accountMenuBtn = document.getElementById("account-menu-btn");
const accountPopover = document.getElementById("account-popover");

function closeAccountPopover() {
  accountPopover?.classList.add("hidden");
  accountMenuBtn?.setAttribute("aria-expanded", "false");
}

function toggleAccountPopover(event) {
  event?.stopPropagation();
  if (!accountPopover) return;
  const isHidden = accountPopover.classList.contains("hidden");
  accountPopover.classList.toggle("hidden", !isHidden);
  accountMenuBtn?.setAttribute("aria-expanded", String(isHidden));
}

accountMenuBtn?.addEventListener("click", toggleAccountPopover);
document.addEventListener("click", (event) => {
  if (
    accountPopover &&
    !accountPopover.classList.contains("hidden") &&
    !accountPopover.contains(event.target) &&
    !accountMenuBtn?.contains(event.target)
  ) {
    closeAccountPopover();
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    closeSidebar();
    closeAccountPopover();
    closeManageAccessModal();
  }
});
window.addEventListener("resize", () => {
  if (window.innerWidth >= 768) {
    backdrop?.classList.add("hidden");
  }
});

const SYNC_STORAGE_KEY = "frs_sync_bundle_v1";
const ATTENDANCE_STORAGE_KEY = "frs_attendance_records";
let syncInFlight = null;

function getLocalDateStr(dateObj = new Date()) {
  try {
    const parts = new Intl.DateTimeFormat("en-CA", {
      timeZone: "Asia/Kolkata",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).formatToParts(dateObj);
    const y = parts.find((p) => p.type === "year")?.value || "";
    const m = parts.find((p) => p.type === "month")?.value || "";
    const day = parts.find((p) => p.type === "day")?.value || "";
    if (y && m && day) return `${y}-${m}-${day}`;
  } catch (_) {}
  const ist = new Date(dateObj.getTime() + 330 * 60000);
  const y = ist.getUTCFullYear();
  const m = String(ist.getUTCMonth() + 1).padStart(2, "0");
  const day = String(ist.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function getLocalTimeStr(dateObj = new Date()) {
  try {
    return new Intl.DateTimeFormat("en-US", {
      timeZone: "Asia/Kolkata",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: true,
    }).format(dateObj);
  } catch (_) {
    const ist = new Date(dateObj.getTime() + 330 * 60000);
    return ist.toISOString().slice(11, 19);
  }
}

function loadLocalAttendanceRecords() {
  try {
    const raw = localStorage.getItem(ATTENDANCE_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) return parsed;
    }
  } catch (_) {}
  const bundle = loadSyncBundle();
  return Array.isArray(bundle?.attendance) ? bundle.attendance : [];
}

function saveLocalAttendanceRecords(records) {
  if (!Array.isArray(records)) return;
  try {
    localStorage.setItem(ATTENDANCE_STORAGE_KEY, JSON.stringify(records));
  } catch (_) {}
}

function normRoll(r) {
  return String(r ?? "").trim().toUpperCase();
}

function attendanceAtomicKey(dateStr, rollRaw) {
  const recDate = String(dateStr || "").trim().slice(0, 10);
  const roll = normRoll(rollRaw);
  if (!recDate || !roll) return "";
  return `${recDate}_${roll}`;
}

function upsertLocalAttendanceRecords(incoming, useBrowserTimestamp = false) {
  if (!Array.isArray(incoming) || incoming.length === 0) return loadLocalAttendanceRecords();
  const existing = loadLocalAttendanceRecords();
  const byKey = new Map();

  const normalize = (rec, allowBrowserTs) => {
    const roll = normRoll(rec?.roll_no || rec?.roll_number);
    const rawDate = String(rec?.date || "").trim().slice(0, 10);
    const rawTime = String(rec?.time || "").trim();
    const recDate = allowBrowserTs ? getLocalDateStr() : rawDate;
    const recTime = allowBrowserTs
      ? getLocalTimeStr()
      : rawTime && rawTime !== "—" && rawTime !== "--"
        ? rawTime
        : "--";
    if (!roll || !/^\d{4}-\d{2}-\d{2}$/.test(recDate)) return null;
    return {
      ...rec,
      roll_no: roll,
      roll_number: roll,
      date: recDate,
      time: recTime,
      status: rec?.status || "Present",
    };
  };

  // CRITICAL: Always preserve existing records' original IST date & time
  existing.forEach((rec) => {
    const norm = normalize(rec, false);
    if (!norm) return;
    const key = attendanceAtomicKey(norm.date, norm.roll_no);
    if (key) byKey.set(key, norm);
  });

  incoming.forEach((rec) => {
    const norm = normalize(rec, useBrowserTimestamp);
    if (!norm) return;
    const key = attendanceAtomicKey(norm.date, norm.roll_no);
    if (!key) return;
    const prev = byKey.get(key);
    // Preserve original IST check-in timestamp if already marked Present
    if (
      prev &&
      String(prev.status || "").toLowerCase() === "present" &&
      String(norm.status || "").toLowerCase() === "present" &&
      prev.time &&
      prev.time !== "—"
    ) {
      if (useBrowserTimestamp) return;
      norm.time = prev.time;
    }
    byKey.set(key, norm);
  });

  const merged = Array.from(byKey.values()).sort((a, b) =>
    `${b.date} ${b.time}`.localeCompare(`${a.date} ${a.time}`)
  );
  saveLocalAttendanceRecords(merged);
  saveAttendanceToBundle(merged);
  return merged;
}

function buildPresentMapForDate(allRecords, selectedDate) {
  const targetDate = String(selectedDate || getLocalDateStr()).trim().slice(0, 10);
  const presentMap = new Map();
  (Array.isArray(allRecords) ? allRecords : []).forEach((r) => {
    const recDate = String(r?.date || "").trim().slice(0, 10);
    const roll = normRoll(r?.roll_no || r?.roll_number);
    const isPresent = String(r?.status || "").trim().toLowerCase() === "present";
    if (!roll || !recDate || recDate !== targetDate || !isPresent) return;
    if (!presentMap.has(roll)) {
      presentMap.set(roll, {
        ...r,
        roll_no: roll,
        roll_number: roll,
        date: recDate,
        status: "Present",
      });
    }
  });
  return presentMap;
}

function logAttendanceMarked(rec) {
  if (!rec) return;
  const roll = normRoll(rec.roll_no || rec.roll_number);
  const istDate = String(rec.date || getLocalDateStr()).trim().slice(0, 10);
  const ts = String(rec.time || getLocalTimeStr()).trim();
  const todayPresentMap = buildPresentMapForDate(loadLocalAttendanceRecords(), istDate);
  const totalEnrolled = (loadSyncBundle()?.students || []).length;
  console.log(
    `[ATTENDANCE MARKED] roll=${roll} date=${istDate} time=${ts} | Marked ${todayPresentMap.size} / ${totalEnrolled} total`
  );
}

function getTodayLocalAttendance() {
  const today = getLocalDateStr();
  return Array.from(buildPresentMapForDate(loadLocalAttendanceRecords(), today).values());
}

function loadLocalEmbeddingsMap() {
  try {
    const bundle = loadSyncBundle();
    if (bundle?.embeddings && typeof bundle.embeddings === "object") {
      return bundle.embeddings;
    }
    const raw = localStorage.getItem(EMBEDDINGS_STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch (_) {
    return {};
  }
}

function saveLocalEmbeddingsMap(embeddingsMap) {
  if (!embeddingsMap || typeof embeddingsMap !== "object") return;
  try {
    localStorage.setItem(EMBEDDINGS_STORAGE_KEY, JSON.stringify(embeddingsMap));
  } catch (_) {}
}

function getPoseCue(sampleIndex, totalCount) {
  const ratio = totalCount > 0 ? sampleIndex / totalCount : 0;
  if (ratio < 0.27) return "Look straight at the camera";
  if (ratio < 0.54) return "Turn head slightly left";
  if (ratio < 0.80) return "Turn head slightly right";
  return "Slight nod or natural smile";
}

function isDescriptorDuplicate(candidateVec, existingVecs, minDistance = 0.14) {
  if (!Array.isArray(candidateVec) || !existingVecs.length) return false;
  const distFn = window.frsFaceEngine?.euclideanDistance;
  if (typeof distFn !== "function") return false;
  for (let i = 0; i < existingVecs.length; i++) {
    if (distFn(candidateVec, existingVecs[i]) < minDistance) {
      return true;
    }
  }
  return false;
}

function mergeDescriptorsCapped(existingVecs, newVecs, maxCount = MAX_DESCRIPTORS_PER_STUDENT) {
  const validExisting = (Array.isArray(existingVecs) ? existingVecs : []).filter(
    (v) => Array.isArray(v) && v.length === 128
  );
  const validNew = (Array.isArray(newVecs) ? newVecs : []).filter(
    (v) => Array.isArray(v) && v.length === 128
  );
  const combined = [...validExisting, ...validNew];
  if (combined.length <= maxCount) return combined;
  // Drop oldest vectors first so the newest lighting/pose adaptations are kept
  return combined.slice(combined.length - maxCount);
}

function saveSyncBundle(bundle) {
  if (!bundle) return;
  if (bundle.embeddings && typeof bundle.embeddings === "object") {
    saveLocalEmbeddingsMap(bundle.embeddings);
  }
  try {
    localStorage.setItem(SYNC_STORAGE_KEY, JSON.stringify(bundle));
  } catch (err) {
    try {
      localStorage.setItem(
        SYNC_STORAGE_KEY,
        JSON.stringify({
          students: bundle.students || [],
          embeddings: bundle.embeddings || loadLocalEmbeddingsMap(),
          model_b64: bundle.model_b64 || null,
        })
      );
    } catch (_) {}
  }
}

function loadSyncBundle() {
  try {
    const raw = localStorage.getItem(SYNC_STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch (_) {
    return null;
  }
}

function saveAttendanceToBundle(attendance, students = null) {
  const existing = loadSyncBundle() || {};
  const next = {
    ...existing,
    ...(Array.isArray(attendance) ? { attendance } : {}),
    ...(Array.isArray(students) ? { students } : {}),
  };
  saveSyncBundle(next);
}

async function syncModelToBackendIfNeeded() {
  const bundle = loadSyncBundle();
  if (
    !bundle ||
    (!bundle.model_b64 &&
      !bundle.dataset &&
      !(Array.isArray(bundle.students) && bundle.students.length) &&
      !(Array.isArray(bundle.attendance) && bundle.attendance.length))
  ) {
    return false;
  }
  if (syncInFlight) return syncInFlight;

  syncInFlight = (async () => {
    try {
      const res = await apiFetch("/api/sync-model", {
        method: "POST",
        body: JSON.stringify(bundle),
      });
      if (res?.summary) renderReviewSummary(res.summary);
      return Boolean(res?.model?.trained || res?.ok);
    } catch (_) {
      return false;
    } finally {
      syncInFlight = null;
    }
  })();

  return syncInFlight;
}

window.saveSyncBundle = saveSyncBundle;
window.saveAttendanceToBundle = saveAttendanceToBundle;
window.saveLocalAttendanceRecords = saveLocalAttendanceRecords;
window.loadSyncBundle = loadSyncBundle;
window.syncModelToBackendIfNeeded = syncModelToBackendIfNeeded;
window.getTodayIST = getLocalDateStr;
window.normRoll = normRoll;

function activateTab(tabKey) {
  const key = TAB_META[tabKey] ? tabKey : "enroll";
  const meta = TAB_META[key];

  const codeEl = document.getElementById("page-section-code");
  if (codeEl && meta.code) codeEl.textContent = meta.code;
  document.getElementById("page-heading").textContent = meta.title;
  document.getElementById("page-subheading").textContent = meta.subtitle;

  document.querySelectorAll(".sidebar-tab").forEach((btn) => {
    const isActive = btn.dataset.tab === key;
    btn.className = isActive ? ACTIVE_NAV_CLASS : INACTIVE_NAV_CLASS;
  });

  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("hidden", panel.id !== `panel-${key}`);
  });

  if (window.location.hash !== `#${key}`) {
    history.replaceState(null, "", `#${key}`);
  }
  closeSidebar();
  closeAccountPopover();

  // Release inactive tab cameras
  if (key !== "enroll") stopEnrollCamera();
  if (key !== "attendance") stopAttendanceCamera();

  if (key === "enroll") {
    initFilmstrip();
    loadStudents();
  }
  if (key === "attendance") {
    syncModelToBackendIfNeeded().finally(() => {
      loadStudents();
      loadTodayAttendance();
    });
  }
  if (key === "review") {
    syncModelToBackendIfNeeded().finally(() => {
      loadStudents();
      const overrideDate = document.getElementById("override-date");
      if (overrideDate && !overrideDate.value) {
        overrideDate.value = getLocalDateStr();
      }
      loadReviewAttendance();
    });
  }
  if (key === "math-lab") {
    syncModelToBackendIfNeeded().finally(() => {
      loadStudents().then(() => autoSelectFirstLabStudent());
      loadMathLab();
    });
  }
}

document.querySelectorAll(".sidebar-tab").forEach((btn) => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
});

// ---------------------------------------------------------------------------
// Auth Profile, Firebase Route Protection & Logout
// ---------------------------------------------------------------------------

function whenFrsAuthReady() {
  if (window.frsAuth) return Promise.resolve(window.frsAuth);
  return new Promise((resolve) => {
    window.addEventListener("frs-auth-ready", () => resolve(window.frsAuth), { once: true });
  });
}

function renderSidebarTeacherFromFirebase(user) {
  const email = user?.email || "";
  const displayName = user?.displayName || (email ? email.split("@")[0] : "Teacher");
  const initialsSource = user?.displayName || email || "T";
  const initials = initialsSource
    .replace(/@.*/, "")
    .split(/[\s._-]+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase() || "")
    .join("");

  const avatarEl = document.getElementById("teacher-avatar");
  const nameEl = document.getElementById("teacher-name");
  const metaEl = document.getElementById("teacher-meta");
  const handleEl = document.getElementById("teacher-handle");
  const adminWrap = document.getElementById("admin-manage-access-wrap");
  if (avatarEl) avatarEl.textContent = initials || "T";
  if (nameEl) nameEl.textContent = displayName;
  if (metaEl) metaEl.textContent = email || "@teacher";
  if (handleEl) handleEl.textContent = email ? email.split("@")[0] : displayName;
  if (adminWrap) {
    const syncAdmin = Boolean(window.frsAuth?.isAdminEmail?.(email));
    adminWrap.classList.toggle("hidden", !syncAdmin);
    if (!syncAdmin && email && window.frsAuth?.isAdminUser) {
      window.frsAuth.isAdminUser(email).then((isFirestoreAdmin) => {
        if (isFirestoreAdmin) {
          adminWrap.classList.remove("hidden");
        }
      });
    }
  }
}

let cloudLoadedOnce = false;

function initFirebaseRouteProtection() {
  whenFrsAuthReady().then((frsAuth) => {
    frsAuth.onAuthChange(async (user) => {
      if (isSigningOut) return;
      if (!user) {
        window.location.replace("/login");
        return;
      }

      const accessStatus = await frsAuth.checkTeacherAccess(user.email);
      if (isSigningOut) return;
      if (accessStatus !== "approved") {
        await frsAuth.logout();
        window.location.replace("/login");
        return;
      }

      renderSidebarTeacherFromFirebase(user);
      await frsAuth.syncBackendSession(user);
      if (isSigningOut) return;

      if (!cloudLoadedOnce) {
        cloudLoadedOnce = true;
        const cloudRes = await window.frsCloud?.loadAllFromCloud?.();
        if (isSigningOut) return;
        if (cloudRes && (cloudRes.studentsCount > 0 || cloudRes.attendanceCount > 0)) {
          await loadStudents();
          renderTodayAttendanceList(getTodayLocalAttendance());
          await loadReviewAttendance();
        }
      }
    });
  });
}

async function loadTeacherProfile() {
  try {
    const { teacher } = await apiFetch("/api/auth/me");
    const emailOrUser = teacher.email || teacher.username || "";
    const initials = (teacher.full_name || emailOrUser || "T")
      .split(/[\s._-]+/)
      .filter(Boolean)
      .slice(0, 2)
      .map((part) => part[0]?.toUpperCase() || "")
      .join("");
    document.getElementById("teacher-avatar").textContent = initials || "T";
    document.getElementById("teacher-name").textContent = teacher.full_name || emailOrUser;
    document.getElementById("teacher-meta").textContent = emailOrUser.includes("@")
      ? emailOrUser
      : `@${teacher.username} · ${teacher.department}`;
    const handleEl = document.getElementById("teacher-handle");
    if (handleEl) {
      handleEl.textContent = emailOrUser.includes("@")
        ? emailOrUser.split("@")[0]
        : teacher.username || teacher.full_name || "teacher";
    }
    const adminWrap = document.getElementById("admin-manage-access-wrap");
    if (adminWrap && emailOrUser.includes("@")) {
      const isSyncAdmin = Boolean(window.frsAuth?.isAdminEmail?.(emailOrUser));
      if (isSyncAdmin) {
        adminWrap.classList.remove("hidden");
      } else if (window.frsAuth?.isAdminUser) {
        window.frsAuth.isAdminUser(emailOrUser).then((isFirestoreAdmin) => {
          adminWrap.classList.toggle("hidden", !isFirestoreAdmin);
        });
      }
    }
  } catch {
    // apiFetch already redirects on 401
  }
}

function stopAllMediaStreamsSafely() {
  try {
    stopEnrollCamera();
  } catch (_) {}
  try {
    stopAttendanceCamera();
  } catch (_) {}
  [document.getElementById("enroll-video"), document.getElementById("attendance-video")].forEach((vid) => {
    try {
      const stream = vid?.srcObject;
      if (stream && typeof stream.getTracks === "function") {
        stream.getTracks().forEach((track) => {
          try {
            track.stop();
          } catch (_) {}
        });
      }
      if (vid) vid.srcObject = null;
    } catch (_) {}
  });
}

function clearAuthStorageKeys() {
  const authKeyPattern = /(auth|session|token|teacher|login|firebase:authUser|frs_pending_toast)/i;
  [window.localStorage, window.sessionStorage].forEach((store) => {
    try {
      if (!store) return;
      const keys = [];
      for (let i = 0; i < store.length; i++) {
        const k = store.key(i);
        if (k && authKeyPattern.test(k)) {
          keys.push(k);
        }
      }
      keys.forEach((k) => store.removeItem(k));
    } catch (_) {}
  });
}

async function handleSignOut(event) {
  event?.preventDefault?.();
  if (isSigningOut) return;
  isSigningOut = true;
  window.__frsIsSigningOut = true;

  const btn = event?.currentTarget || document.getElementById("logout-btn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Signing out...";
  }

  // Clean shutdown of cameras, timers, speech, modals, drawer, and body/html classes
  try {
    isEnrolling = false;
    isRecognizing = false;
    if (enrollDetectTimer) {
      clearInterval(enrollDetectTimer);
      enrollDetectTimer = null;
    }
    if (attendanceLoopTimer) {
      clearInterval(attendanceLoopTimer);
      attendanceLoopTimer = null;
    }
    stopAllMediaStreamsSafely();
    try {
      window.speechSynthesis?.cancel();
    } catch (_) {}
    try {
      closeManageAccessModal();
    } catch (_) {}
    try {
      closeSidebar();
    } catch (_) {}
    try {
      document.querySelectorAll("[data-samples-drawer]").forEach((row) => row.classList.add("hidden"));
      window.__expandedSampleRolls?.clear?.();
    } catch (_) {}
    [document.documentElement, document.body].forEach((el) => {
      el?.classList?.remove("overflow-hidden", "backdrop-blur", "backdrop-blur-sm", "pointer-events-none");
    });
  } catch (_) {}

  // Independent client/server logout steps (Promise.allSettled + 3s timeout on Firebase signOut)
  const firebaseStep = (async () => {
    try {
      const frsAuth = await Promise.race([
        whenFrsAuthReady(),
        new Promise((resolve) => setTimeout(() => resolve(null), 1500)),
      ]);
      if (frsAuth?.logout) {
        await frsAuth.logout();
      }
    } catch (_) {}
  })();

  const backendStep = fetch("/api/auth/logout", {
    method: "POST",
    credentials: "include",
    cache: "no-store",
  }).catch(() => {});

  try {
    await Promise.allSettled([firebaseStep, backendStep]);
    clearAuthStorageKeys();
  } finally {
    window.location.replace("/login?logged_out=1");
  }
}

window.addEventListener("pageshow", (event) => {
  if (event.persisted || isSigningOut || window.__frsIsSigningOut) {
    window.location.replace("/login");
  }
});

document.querySelectorAll('#logout-btn, [data-action="logout"], .logout-btn').forEach((btn) => {
  btn.addEventListener("click", handleSignOut);
});

// ---------------------------------------------------------------------------
// Admin-Only Manage Teacher Access Modal
// ---------------------------------------------------------------------------

async function loadAccessRequestsModal() {
  const listEl = document.getElementById("access-requests-list");
  if (!listEl) return;

  listEl.innerHTML = `<p class="py-6 text-center text-xs text-slate-400">Loading access requests…</p>`;
  try {
    const frsAuth = await whenFrsAuthReady();
    const requests = await frsAuth.getAllAccessRequests();
    requests.sort((a, b) => a.email.localeCompare(b.email));

    if (requests.length === 0) {
      listEl.innerHTML = `<p class="rounded-xl border border-dashed border-slate-800 py-8 text-center text-xs text-slate-400">No teacher access requests yet. Use Pre-Approve Email above to add a teacher.</p>`;
      return;
    }

    const pendingList = requests.filter((r) => r.status === "pending");
    const approvedList = requests.filter((r) => r.status === "approved");
    const rejectedList = requests.filter((r) => r.status === "rejected");

    const renderRow = (req) => {
      const status = req.status || "pending";
      const badge =
        status === "approved"
          ? `<span class="rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 font-mono-math text-[10px] font-semibold uppercase text-emerald-700">Approved</span>`
          : status === "rejected"
            ? `<span class="rounded-full border border-rose-200 bg-rose-50 px-2.5 py-0.5 font-mono-math text-[10px] font-semibold uppercase text-rose-700">Rejected</span>`
            : `<span class="rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 font-mono-math text-[10px] font-semibold uppercase text-amber-700">Pending</span>`;

      let actionsHtml = "";
      if (status === "pending") {
        actionsHtml = `
          <button
            type="button"
            data-access-approve="${escapeHtml(req.email)}"
            class="rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-700 transition hover:bg-emerald-100"
          >
            Approve
          </button>
          <button
            type="button"
            data-access-reject="${escapeHtml(req.email)}"
            class="rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-[11px] font-semibold text-rose-700 transition hover:bg-rose-100"
          >
            Reject
          </button>`;
      } else if (status === "approved") {
        actionsHtml = `
          <button
            type="button"
            data-access-revoke="${escapeHtml(req.email)}"
            class="rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-[11px] font-semibold text-rose-700 transition hover:bg-rose-100"
          >
            Revoke
          </button>`;
      } else {
        actionsHtml = `
          <button
            type="button"
            data-access-approve="${escapeHtml(req.email)}"
            class="rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-700 transition hover:bg-emerald-100"
          >
            Approve
          </button>`;
      }

      return `
        <div class="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50/80 px-4 py-3">
          <div class="min-w-0 flex-1">
            <div class="flex flex-wrap items-center gap-2">
              <p class="truncate font-mono-math text-xs font-semibold text-slate-900">${escapeHtml(req.email)}</p>
              ${badge}
            </div>
            ${req.name ? `<p class="mt-0.5 truncate text-[11px] text-slate-500">${escapeHtml(req.name)}</p>` : ""}
          </div>
          <div class="flex items-center gap-2">${actionsHtml}</div>
        </div>`;
    };

    const sectionsHtml = [
      `<div>
        <div class="mb-2 flex items-center justify-between">
          <h3 class="font-mono-math text-[11px] font-semibold uppercase tracking-wider text-amber-700">
            Pending Requests (${pendingList.length})
          </h3>
        </div>
        <div class="space-y-2">
          ${
            pendingList.length > 0
              ? pendingList.map(renderRow).join("")
              : `<p class="rounded-xl border border-dashed border-slate-200 bg-slate-50/50 px-4 py-3 text-center text-xs text-slate-500">No pending requests.</p>`
          }
        </div>
      </div>`,
      `<div>
        <div class="mb-2 flex items-center justify-between">
          <h3 class="font-mono-math text-[11px] font-semibold uppercase tracking-wider text-emerald-700">
            Approved Teachers (${approvedList.length})
          </h3>
        </div>
        <div class="space-y-2">
          ${
            approvedList.length > 0
              ? approvedList.map(renderRow).join("")
              : `<p class="rounded-xl border border-dashed border-slate-200 bg-slate-50/50 px-4 py-3 text-center text-xs text-slate-500">No approved teachers yet.</p>`
          }
        </div>
      </div>`,
    ];

    if (rejectedList.length > 0) {
      sectionsHtml.push(`
        <div>
          <div class="mb-2 flex items-center justify-between">
            <h3 class="font-mono-math text-[11px] font-semibold uppercase tracking-wider text-rose-700">
              Rejected (${rejectedList.length})
            </h3>
          </div>
          <div class="space-y-2">${rejectedList.map(renderRow).join("")}</div>
        </div>`);
    }

    listEl.innerHTML = `<div class="space-y-4">${sectionsHtml.join("")}</div>`;

    listEl.querySelectorAll("[data-access-approve]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const targetEmail = btn.getAttribute("data-access-approve");
        btn.disabled = true;
        try {
          await frsAuth.setTeacherAccessStatus(targetEmail, "approved");
          showToast(`Approved access for ${targetEmail}.`);
          await loadAccessRequestsModal();
        } catch (err) {
          showToast(err.message || "Could not approve teacher.", "error");
          btn.disabled = false;
        }
      });
    });

    listEl.querySelectorAll("[data-access-reject], [data-access-revoke]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const targetEmail =
          btn.getAttribute("data-access-reject") || btn.getAttribute("data-access-revoke");
        const isReject = btn.hasAttribute("data-access-reject");
        btn.disabled = true;
        try {
          await frsAuth.setTeacherAccessStatus(targetEmail, "rejected");
          showToast(`${isReject ? "Rejected" : "Revoked"} access for ${targetEmail}.`);
          await loadAccessRequestsModal();
        } catch (err) {
          showToast(err.message || "Could not update teacher access.", "error");
          btn.disabled = false;
        }
      });
    });
  } catch (err) {
    listEl.innerHTML = `<p class="py-6 text-center text-xs text-rose-300">${escapeHtml(err.message)}</p>`;
  }
}

function openManageAccessModal() {
  closeAccountPopover();
  const modal = document.getElementById("manage-access-modal");
  if (!modal) return;
  modal.classList.remove("hidden");
  modal.classList.add("flex");
  loadAccessRequestsModal();
}

function closeManageAccessModal() {
  const modal = document.getElementById("manage-access-modal");
  if (!modal) return;
  modal.classList.add("hidden");
  modal.classList.remove("flex");
}

document.getElementById("open-manage-access-btn")?.addEventListener("click", openManageAccessModal);
document.getElementById("close-manage-access-btn")?.addEventListener("click", closeManageAccessModal);
document.getElementById("manage-access-modal")?.addEventListener("click", (event) => {
  if (event.target?.id === "manage-access-modal") {
    closeManageAccessModal();
  }
});

document.getElementById("preapprove-email-form")?.addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.getElementById("preapprove-email-input");
  const btn = document.getElementById("preapprove-email-btn");
  const email = (input?.value || "").trim().toLowerCase();
  if (!email || !email.includes("@")) {
    showToast("Please enter a valid email address.", "error");
    return;
  }

  if (btn) btn.disabled = true;
  try {
    const frsAuth = await whenFrsAuthReady();
    await frsAuth.setTeacherAccessStatus(email, "approved");
    if (input) input.value = "";
    showToast(`Pre-approved ${email}.`);
    await loadAccessRequestsModal();
  } catch (err) {
    showToast(err.message || "Could not pre-approve email.", "error");
  } finally {
    if (btn) btn.disabled = false;
  }
});

// ---------------------------------------------------------------------------
// Enroll Student: 20-Sample Filmstrip & Live Haar Cascade Webcam
// ---------------------------------------------------------------------------

const enrollVideo = document.getElementById("enroll-video");
const enrollOverlay = document.getElementById("enroll-overlay");
const enrollPlaceholder = document.getElementById("enroll-camera-placeholder");
const enrollStartCamBtn = document.getElementById("enroll-start-cam-btn");
const enrollStopCamBtn = document.getElementById("enroll-stop-cam-btn");
const haarBadge = document.getElementById("haar-status-badge");
const filmstripEl = document.getElementById("sample-filmstrip");
const filmstripCountEl = document.getElementById("filmstrip-count");

const captureCanvas = document.createElement("canvas");

function initFilmstrip(forceReset = false) {
  if (!filmstripEl) return;
  if (!forceReset && filmstripEl.children.length === TOTAL_ENROLL_SAMPLES) return;

  filmstripEl.innerHTML = Array.from({ length: TOTAL_ENROLL_SAMPLES }, (_, idx) => {
    const label = String(idx + 1).padStart(2, "0");
    return `
      <div
        id="sample-slot-${idx + 1}"
        class="flex aspect-square items-center justify-center overflow-hidden rounded-lg border border-slate-800 bg-slate-950 font-mono-math text-[10px] text-slate-600"
      >
        ${label}
      </div>`;
  }).join("");
  if (filmstripCountEl) filmstripCountEl.textContent = `0 / ${TOTAL_ENROLL_SAMPLES}`;
}

function setSampleSlot(index1Based, dataUrl) {
  const slot = document.getElementById(`sample-slot-${index1Based}`);
  if (!slot) return;
  slot.className =
    "relative aspect-square overflow-hidden rounded-lg border border-emerald-500/40 bg-slate-950";
  slot.innerHTML = `<img src="${dataUrl}" alt="Sample ${index1Based}" class="h-full w-full object-cover" />`;
  if (filmstripCountEl) filmstripCountEl.textContent = `${index1Based} / ${TOTAL_ENROLL_SAMPLES}`;
}

function setHaarBadge(state, text) {
  if (!haarBadge) return;
  const styles = {
    off: "bg-slate-800 text-slate-400 ring-slate-700",
    searching: "bg-amber-500/15 text-amber-300 ring-amber-500/30",
    locked: "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30",
    capturing: "bg-sky-500/15 text-sky-300 ring-sky-500/30",
    error: "bg-rose-500/15 text-rose-300 ring-rose-500/30",
  };
  haarBadge.className = `rounded-full px-2.5 py-1 text-[11px] font-medium ring-1 ${styles[state] || styles.off}`;
  haarBadge.textContent = text;
}

function grabEnrollFrameDataUrl(targetWidth = 320, targetHeight = 240, quality = 0.6) {
  if (!enrollVideo || !enrollVideo.videoWidth || !enrollVideo.videoHeight) return null;
  captureCanvas.width = targetWidth;
  captureCanvas.height = targetHeight;
  const ctx = captureCanvas.getContext("2d");
  ctx.drawImage(enrollVideo, 0, 0, targetWidth, targetHeight);
  return captureCanvas.toDataURL("image/jpeg", quality);
}

function drawFaceOverlay(box, frameWidth, frameHeight, labelText = "Face Locked") {
  if (!enrollOverlay) return;
  const rect = enrollOverlay.getBoundingClientRect();
  const displayW = Math.max(1, Math.round(rect.width));
  const displayH = Math.max(1, Math.round(rect.height));
  if (enrollOverlay.width !== displayW || enrollOverlay.height !== displayH) {
    enrollOverlay.width = displayW;
    enrollOverlay.height = displayH;
  }

  const ctx = enrollOverlay.getContext("2d");
  ctx.clearRect(0, 0, displayW, displayH);

  if (!box || !frameWidth || !frameHeight) return;

  // Compute object-cover scaling to align box accurately with video frame
  const scale = Math.max(displayW / frameWidth, displayH / frameHeight);
  const offsetX = (displayW - frameWidth * scale) / 2;
  const offsetY = (displayH - frameHeight * scale) / 2;

  const x = box.x * scale + offsetX;
  const y = box.y * scale + offsetY;
  const w = box.w * scale;
  const h = box.h * scale;

  ctx.strokeStyle = "#34d399";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(x, y, w, h);

  // Corner brackets
  const c = Math.min(20, w * 0.2, h * 0.2);
  ctx.strokeStyle = "#a7f3d0";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(x, y + c); ctx.lineTo(x, y); ctx.lineTo(x + c, y);
  ctx.moveTo(x + w - c, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + c);
  ctx.moveTo(x, y + h - c); ctx.lineTo(x, y + h); ctx.lineTo(x + c, y + h);
  ctx.moveTo(x + w - c, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - c);
  ctx.stroke();

  // Label pill
  ctx.font = "600 12px 'JetBrains Mono', monospace";
  const textW = ctx.measureText(labelText).width;
  const pillY = Math.max(6, y - 24);
  ctx.fillStyle = "rgba(16, 185, 129, 0.9)";
  ctx.fillRect(x, pillY, textW + 14, 20);
  ctx.fillStyle = "#022c22";
  ctx.fillText(labelText, x + 7, pillY + 14);
}

function clearOverlay() {
  if (!enrollOverlay) return;
  const ctx = enrollOverlay.getContext("2d");
  ctx?.clearRect(0, 0, enrollOverlay.width, enrollOverlay.height);
}

// ---------------------------------------------------------------------------
// Browser-Side Face Detection (MediaPipe CDN with Centered Guide Fallback)
// ---------------------------------------------------------------------------

let mpDetector = null;
let mpInitFailed = false;
let mpLastResult = null;
let mpPendingResolve = null;

async function getBrowserFaceDetector() {
  if (mpInitFailed) return null;
  if (mpDetector) return mpDetector;
  if (typeof window.FaceDetection !== "function") {
    mpInitFailed = true;
    return null;
  }
  try {
    const detector = new window.FaceDetection({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_detection/${file}`,
    });
    detector.setOptions({ model: "short", minDetectionConfidence: 0.5 });
    detector.onResults((results) => {
      mpLastResult = results;
      if (mpPendingResolve) {
        const resolve = mpPendingResolve;
        mpPendingResolve = null;
        resolve(results);
      }
    });
    mpDetector = detector;
    return mpDetector;
  } catch (err) {
    mpInitFailed = true;
    return null;
  }
}

function getCenteredGuideBox(vw, vh) {
  const w = Math.round(vw * 0.46);
  const h = Math.round(vh * 0.68);
  const x = Math.round((vw - w) / 2);
  const y = Math.round((vh - h) / 2);
  return {
    detected: true,
    fallback: true,
    box: { x, y, w, h },
    frame_width: vw,
    frame_height: vh,
  };
}

async function detectFaceInBrowser(source) {
  if (!source) return null;
  const vw = source.videoWidth || source.width;
  const vh = source.videoHeight || source.height;
  if (!vw || !vh) return null;

  const detector = await getBrowserFaceDetector();
  if (!detector) {
    return getCenteredGuideBox(vw, vh);
  }

  try {
    const results = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        mpPendingResolve = null;
        resolve({ detections: [] });
      }, 350);
      mpPendingResolve = (res) => {
        clearTimeout(timer);
        resolve(res);
      };
      detector.send({ image: source }).catch((err) => {
        clearTimeout(timer);
        mpPendingResolve = null;
        reject(err);
      });
    });

    const dets = results?.detections || [];
    if (dets.length === 0) {
      return { detected: false, fallback: false, box: null, frame_width: vw, frame_height: vh };
    }

    // Pick the largest/closest face bounding box in the frame (ignore background faces)
    let largestDet = dets[0];
    let largestArea =
      (largestDet.boundingBox?.width || 0) * (largestDet.boundingBox?.height || 0);
    for (let i = 1; i < dets.length; i += 1) {
      const candidate = dets[i];
      const area =
        (candidate.boundingBox?.width || 0) * (candidate.boundingBox?.height || 0);
      if (area > largestArea) {
        largestDet = candidate;
        largestArea = area;
      }
    }

    const bb = largestDet.boundingBox;
    const rawW = Math.round(bb.width * vw);
    const rawH = Math.round(bb.height * vh);
    const rawX = Math.round((bb.xCenter - bb.width / 2) * vw);
    const rawY = Math.round((bb.yCenter - bb.height / 2) * vh);
    const x = Math.max(0, rawX);
    const y = Math.max(0, rawY);
    const w = Math.max(20, Math.min(vw - x, rawW));
    const h = Math.max(20, Math.min(vh - y, rawH));

    return {
      detected: true,
      fallback: false,
      count: dets.length,
      box: { x, y, w, h },
      frame_width: vw,
      frame_height: vh,
    };
  } catch (err) {
    mpInitFailed = true;
    return getCenteredGuideBox(vw, vh);
  }
}

function captureFreshVideoCanvas(video) {
  if (!video || !video.videoWidth || !video.videoHeight) return null;
  const frameCanvas = document.createElement("canvas");
  frameCanvas.width = video.videoWidth;
  frameCanvas.height = video.videoHeight;
  const ctx = frameCanvas.getContext("2d");
  ctx.drawImage(video, 0, 0, frameCanvas.width, frameCanvas.height);
  return frameCanvas;
}

function cropFace100x100(source, box, quality = 0.8) {
  if (!source || !box) return null;
  const sw = source.videoWidth || source.width;
  const sh = source.videoHeight || source.height;
  if (!sw || !sh) return null;
  const offscreen = document.createElement("canvas");
  offscreen.width = 100;
  offscreen.height = 100;
  const ctx = offscreen.getContext("2d");
  ctx.drawImage(source, box.x, box.y, box.w, box.h, 0, 0, 100, 100);
  return offscreen.toDataURL("image/jpeg", quality);
}

async function runHaarDetectionTick() {
  if (!enrollCameraStream || enrollDetectBusy || isEnrolling) return;
  if (!enrollVideo || !enrollVideo.videoWidth) return;

  enrollDetectBusy = true;
  try {
    const det = await detectFaceInBrowser(enrollVideo);
    if (!enrollCameraStream || isEnrolling || !det) return;
    if (det.detected && det.box) {
      const label = det.fallback ? "Face Guide" : "Face Detected";
      drawFaceOverlay(det.box, det.frame_width, det.frame_height, label);
      setHaarBadge("locked", det.fallback ? "Face Guide Active" : "Face Detected");
    } else {
      clearOverlay();
      setHaarBadge("searching", "Searching for Face…");
    }
  } finally {
    enrollDetectBusy = false;
  }
}

function startHaarDetectionLoop() {
  stopHaarDetectionLoop();
  runHaarDetectionTick();
  enrollDetectTimer = setInterval(runHaarDetectionTick, 250);
}

function stopHaarDetectionLoop() {
  if (enrollDetectTimer) {
    clearInterval(enrollDetectTimer);
    enrollDetectTimer = null;
  }
}

async function requestMobileCameraStream() {
  if (!window.isSecureContext) {
    const secErr = new Error("Camera access requires a secure HTTPS context.");
    secErr.name = "SecurityError";
    throw secErr;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    const supErr = new Error("Camera API (getUserMedia) is not supported in this browser.");
    supErr.name = "NotSupportedError";
    throw supErr;
  }

  try {
    return await navigator.mediaDevices.getUserMedia({
      video: { facingMode: currentFacingMode },
      audio: false,
    });
  } catch (err) {
    if (err?.name === "OverconstrainedError" || err?.name === "NotFoundError") {
      return await navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false,
      });
    }
    throw err;
  }
}

let currentFacingMode = "user";

function syncVideoMirrorState() {
  const isFront = currentFacingMode === "user";
  attendanceVideo?.classList.toggle("-scale-x-100", isFront);
}

function formatCameraErrorInfo(err) {
  const errName = err?.name || "Error";
  const errMsg = err?.message || "Unknown camera error";
  const debugText = `${errName}: ${errMsg}`;

  if (!window.isSecureContext) {
    return {
      badgeText: "HTTPS Required",
      headline: "Camera requires a secure HTTPS connection.",
      hint: "Confirm the page is opened over https:// and retry.",
      debugText,
      toastText: `Camera blocked: open this page over https:// (${debugText})`,
    };
  }
  if (errName === "NotAllowedError" || errName === "PermissionDeniedError") {
    return {
      badgeText: "Permission Blocked",
      headline: "Camera permission is blocked.",
      hint: "Tap the icon left of the URL bar → Permissions → Camera → Allow, then retry.",
      debugText,
      toastText: "Camera permission blocked. Tap the icon left of the URL bar → Permissions → Camera → Allow, then retry.",
    };
  }
  if (errName === "NotReadableError" || errName === "TrackStartError") {
    return {
      badgeText: "Camera Busy",
      headline: "Camera is busy in another app or tab.",
      hint: "Close any other app or tab using the camera, then retry.",
      debugText,
      toastText: `Camera is busy in another app/tab (${debugText})`,
    };
  }
  if (errName === "OverconstrainedError" || errName === "NotFoundError" || errName === "DevicesNotFoundError") {
    return {
      badgeText: "No Camera Found",
      headline: "No compatible camera found for those constraints.",
      hint: "Ensure a working camera is available on this device and retry.",
      debugText,
      toastText: `No compatible camera found (${debugText})`,
    };
  }
  return {
    badgeText: "Camera Unavailable",
    headline: "Unable to start camera.",
    hint: "Check browser camera permissions and try again.",
    debugText,
    toastText: `Camera error (${debugText})`,
  };
}

function renderCameraPlaceholderError(placeholderElTarget, info) {
  if (!placeholderElTarget) return;
  let errorBox = placeholderElTarget.querySelector("[data-camera-error-box]");
  if (!errorBox) {
    errorBox = document.createElement("div");
    errorBox.setAttribute("data-camera-error-box", "true");
    errorBox.className = "mt-3 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-left";
    placeholderElTarget.appendChild(errorBox);
  }
  errorBox.innerHTML = "";
  const titleEl = document.createElement("p");
  titleEl.className = "text-xs font-semibold text-rose-300";
  titleEl.textContent = info.headline;

  const hintEl = document.createElement("p");
  hintEl.className = "mt-0.5 text-[11px] text-slate-200";
  hintEl.textContent = info.hint;

  const debugEl = document.createElement("p");
  debugEl.className = "mt-1 font-mono text-[10px] text-slate-400 break-all";
  debugEl.textContent = info.debugText;

  errorBox.append(titleEl, hintEl, debugEl);
}

function clearCameraPlaceholderError(placeholderElTarget) {
  placeholderElTarget?.querySelector("[data-camera-error-box]")?.remove();
}

async function startEnrollCamera() {
  if (enrollCameraStream) return true;
  clearCameraPlaceholderError(enrollPlaceholder);
  try {
    // Call getUserMedia immediately inside the tap handler to preserve mobile user-gesture activation
    enrollCameraStream = await requestMobileCameraStream();
    enrollVideo.playsInline = true;
    enrollVideo.muted = true;
    enrollVideo.autoplay = true;
    enrollVideo.srcObject = enrollCameraStream;
    await enrollVideo.play().catch(() => {});
    enrollVideo.classList.remove("hidden");
    enrollOverlay.classList.remove("hidden");
    enrollPlaceholder.classList.add("hidden");
    enrollStartCamBtn.disabled = true;
    enrollStopCamBtn.disabled = false;
    setHaarBadge("searching", "Camera Active");
    startHaarDetectionLoop();
    return true;
  } catch (err) {
    const info = formatCameraErrorInfo(err);
    setHaarBadge("error", info.badgeText);
    renderCameraPlaceholderError(enrollPlaceholder, info);
    showToast(info.toastText, "error");
    return false;
  }
}

function stopEnrollCamera() {
  stopHaarDetectionLoop();
  clearOverlay();
  if (enrollCameraStream) {
    enrollCameraStream.getTracks().forEach((track) => track.stop());
    enrollCameraStream = null;
  }
  if (enrollVideo) {
    enrollVideo.srcObject = null;
    enrollVideo.classList.add("hidden");
  }
  enrollOverlay?.classList.add("hidden");
  enrollPlaceholder?.classList.remove("hidden");
  if (enrollStartCamBtn) enrollStartCamBtn.disabled = false;
  if (enrollStopCamBtn) enrollStopCamBtn.disabled = true;
  setHaarBadge("off", "Camera Off");
}

enrollStartCamBtn?.addEventListener("click", startEnrollCamera);
enrollStopCamBtn?.addEventListener("click", stopEnrollCamera);
document.getElementById("enroll-flip-cam-btn")?.addEventListener("click", async () => {
  currentFacingMode = currentFacingMode === "user" ? "environment" : "user";
  syncVideoMirrorState();
  showToast(`Camera switched to ${currentFacingMode === "user" ? "Front" : "Back"}`);
  if (enrollCameraStream) {
    stopEnrollCamera();
    await startEnrollCamera();
  }
});
document.getElementById("attendance-flip-cam-btn")?.addEventListener("click", async () => {
  currentFacingMode = currentFacingMode === "user" ? "environment" : "user";
  syncVideoMirrorState();
  showToast(`Camera switched to ${currentFacingMode === "user" ? "Front" : "Back"}`);
  if (attendanceCameraStream) {
    stopAttendanceCamera();
    await startAttendanceSession();
  }
});

// ---------------------------------------------------------------------------
// Two-Step Enrollment Workflow
// Step 1: Save Student Details (Pending Face Enrollment)
// Step 2: Select Student & Capture 20 Aligned Samples + Auto PCA Retrain
// ---------------------------------------------------------------------------

document.getElementById("enroll-form")?.addEventListener("submit", async (event) => {
  event.preventDefault();

  const nameInput = document.getElementById("stu-name");
  const rollInput = document.getElementById("stu-roll");
  const sectionInput = document.getElementById("stu-section");
  const saveBtn = document.getElementById("save-student-btn");
  const saveSpinner = document.getElementById("save-student-spinner");
  const saveLabel = document.getElementById("save-student-label");

  const name = nameInput.value.trim();
  const rollNo = rollInput.value.trim().toUpperCase();
  const section = sectionInput.value.trim().toUpperCase();

  if (name.length < 2) {
    showToast("Student name must be at least 2 characters.", "error");
    return;
  }
  if (!rollNo || !section) {
    showToast("Roll number and section are required.", "error");
    return;
  }

  saveBtn.disabled = true;
  saveSpinner?.classList.remove("hidden");
  if (saveLabel) saveLabel.textContent = "Saving…";

  try {
    const res = await apiFetch("/api/students", {
      method: "POST",
      body: JSON.stringify({ name, roll_no: rollNo, section }),
    });
    const saved = res.student;
    nameInput.value = "";
    rollInput.value = "";
    sectionInput.value = "";

    showToast(`Saved ${saved.name} (${saved.roll_no}) — Pending Face Enrollment.`);
    await loadStudents();

    const enrollSelect = document.getElementById("enroll-student-select");
    if (enrollSelect && saved?.roll_no) {
      enrollSelect.value = saved.roll_no;
    }
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    saveBtn.disabled = false;
    saveSpinner?.classList.add("hidden");
    if (saveLabel) saveLabel.textContent = "Save Student";
  }
});

document.getElementById("capture-enroll-btn")?.addEventListener("click", async () => {
  if (isEnrolling) return;

  const enrollSelect = document.getElementById("enroll-student-select");
  const selectedOpt = enrollSelect?.selectedOptions?.[0];
  const rollNo = enrollSelect?.value?.trim().toUpperCase() || "";
  const name = selectedOpt?.dataset?.name || "";
  const section = selectedOpt?.dataset?.section || "";

  if (!rollNo) {
    showToast("Please select a saved student from the dropdown first.", "error");
    return;
  }

  const submitBtn = document.getElementById("capture-enroll-btn");
  const submitLabel = document.getElementById("capture-enroll-label");
  const progressCard = document.getElementById("enroll-progress-card");
  const stageLabel = document.getElementById("enroll-stage-label");
  const sampleCounter = document.getElementById("enroll-sample-counter");
  const progressBar = document.getElementById("enroll-progress-bar");
  const resultCard = document.getElementById("enroll-result-card");

  resultCard.classList.add("hidden");
  resultCard.innerHTML = "";

  // 1. Ensure webcam is running
  const camOk = await startEnrollCamera();
  if (!camOk) return;
  await sleep(300);

  // 2. Begin 15-sample guided multi-pose capture + 128-D embedding extraction
  isEnrolling = true;
  stopHaarDetectionLoop();
  initFilmstrip(true);
  progressCard.classList.remove("hidden");
  progressBar.style.width = "0%";
  sampleCounter.textContent = `0 / ${TOTAL_ENROLL_SAMPLES}`;
  stageLabel.textContent = "Loading Face Engine…";
  submitBtn.disabled = true;
  document.getElementById("capture-enroll-spinner")?.classList.remove("hidden");
  document.getElementById("capture-enroll-icon")?.classList.add("hidden");
  submitLabel.textContent = "Capturing Samples…";
  setHaarBadge("capturing", `Loading Engine…`);

  const collectedSamples = [];
  const collectedDescriptors = [];
  let attempts = 0;
  const maxAttempts = 110;

  try {
    await window.frsFaceEngine?.ensureLoaded?.({
      onStatus: ({ label }) => {
        stageLabel.textContent = label;
      },
    });
    setHaarBadge("capturing", `Capturing 0 / ${TOTAL_ENROLL_SAMPLES}`);

    while (collectedSamples.length < TOTAL_ENROLL_SAMPLES && attempts < maxAttempts) {
      attempts += 1;
      const cue = getPoseCue(collectedSamples.length, TOTAL_ENROLL_SAMPLES);

      const embResult = window.frsFaceEngine
        ? await window.frsFaceEngine.extractDescriptor(enrollVideo)
        : null;

      let detBox = null;
      let frameW = enrollVideo.videoWidth || 640;
      let frameH = enrollVideo.videoHeight || 480;

      if (embResult && embResult.box) {
        if (attempts < 75 && isDescriptorDuplicate(embResult.descriptor, collectedDescriptors, 0.14)) {
          stageLabel.textContent = `${cue} (move slightly for next angle…)`;
          await sleep(160);
          continue;
        }
        detBox = {
          x: embResult.box.x,
          y: embResult.box.y,
          w: embResult.box.width,
          h: embResult.box.height,
        };
      } else if (!window.frsFaceEngine) {
        const det = await detectFaceInBrowser(enrollVideo);
        if (det && det.detected && det.box) {
          detBox = det.box;
          frameW = det.frame_width;
          frameH = det.frame_height;
        }
      } else {
        const reason = window.frsFaceEngine.getStatus?.().lastRejectionReason;
        clearOverlay();
        stageLabel.textContent =
          reason === "blurry"
            ? `${cue} — hold steady (blurry frame skipped)`
            : reason === "tilted"
              ? `${cue} — face closer to center`
              : `${cue} — searching for clear face…`;
        setHaarBadge("searching", `Waiting (${collectedSamples.length}/${TOTAL_ENROLL_SAMPLES})`);
        await sleep(160);
        continue;
      }

      if (!detBox) {
        clearOverlay();
        stageLabel.textContent = `${cue} — searching for face…`;
        setHaarBadge("searching", `Waiting (${collectedSamples.length}/${TOTAL_ENROLL_SAMPLES})`);
        await sleep(160);
        continue;
      }

      const frameUrl = cropFace100x100(enrollVideo, detBox, 0.8);
      if (!frameUrl) {
        await sleep(150);
        continue;
      }

      const response = await fetch("/api/enroll/sample", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ image: frameUrl }),
      });

      if (response.status === 401) {
        window.location.href = "/login?next=/enroll";
        return;
      }
      const data = await response.json().catch(() => ({}));

      if (response.status === 422) {
        clearOverlay();
        stageLabel.textContent = `${cue} — retrying…`;
        setHaarBadge("searching", `Waiting (${collectedSamples.length}/${TOTAL_ENROLL_SAMPLES})`);
        await sleep(180);
        continue;
      }
      if (!response.ok) {
        throw new Error(data.error || "Sample preprocessing failed.");
      }

      collectedSamples.push(data.preview_b64);
      if (embResult?.descriptor) {
        collectedDescriptors.push(embResult.descriptor);
      }
      const count = collectedSamples.length;
      const pct = Math.round((count / TOTAL_ENROLL_SAMPLES) * 100);

      drawFaceOverlay(
        detBox,
        frameW,
        frameH,
        `Captured ${count}/${TOTAL_ENROLL_SAMPLES}`
      );
      setSampleSlot(count, data.preview_b64);
      progressBar.style.width = `${pct}%`;
      sampleCounter.textContent = `${count} / ${TOTAL_ENROLL_SAMPLES}`;
      stageLabel.textContent = `${getPoseCue(count, TOTAL_ENROLL_SAMPLES)} (${count}/${TOTAL_ENROLL_SAMPLES})`;
      setHaarBadge("capturing", `Capturing ${count} / ${TOTAL_ENROLL_SAMPLES}`);

      await sleep(180);
    }

    if (collectedSamples.length < TOTAL_ENROLL_SAMPLES) {
      throw new Error(
        `Only captured ${collectedSamples.length}/${TOTAL_ENROLL_SAMPLES} faces. Ensure good lighting and face the camera.`
      );
    }

    // 4. Persist to SQLite + /dataset/<roll_no>/ + auto-retrain PCA Eigenfaces + 128-D embeddings
    stageLabel.textContent = "Saving matrices, 128-D embeddings & retraining PCA…";
    submitLabel.textContent = "Retraining PCA…";

    const enrolled = await apiFetch("/api/enroll/complete", {
      method: "POST",
      body: JSON.stringify({
        name,
        roll_no: rollNo,
        section,
        samples: collectedSamples,
      }),
    });

    const m = enrolled.model || {};
    stageLabel.textContent = "Enrollment complete & 128-D embeddings saved!";
    setHaarBadge("locked", "Enrollment Complete");

    const modelSummary = m.trained
      ? `Recognition model updated (${m.n_students} student${m.n_students === 1 ? "" : "s"} enrolled).`
      : `Face samples saved (${m.reason || m.error || "awaiting more samples for model training"}).`;

    resultCard.innerHTML = `
      <p class="font-semibold text-emerald-300">✓ Enrolled ${escapeHtml(enrolled.student.name)} (${escapeHtml(enrolled.student.roll_no)} · ${escapeHtml(enrolled.student.section)})</p>
      <p class="mt-1 text-emerald-200/80">${enrolled.dataset.saved_count} grayscale matrices · ${collectedDescriptors.length} 128-D embeddings · ${escapeHtml(modelSummary)}</p>
    `;
    resultCard.classList.remove("hidden");

    const existingEmbeddings = loadLocalEmbeddingsMap();
    const nextEmbeddings = {
      ...existingEmbeddings,
      [enrolled.student.roll_no]: mergeDescriptorsCapped([], collectedDescriptors),
    };

    if (enrolled.sync_bundle) {
      saveSyncBundle({
        ...enrolled.sync_bundle,
        embeddings: nextEmbeddings,
      });
    } else {
      const existingBundle = loadSyncBundle() || {};
      saveSyncBundle({
        ...existingBundle,
        embeddings: nextEmbeddings,
      });
    }

    window.frsCloud?.saveStudentToCloud?.({
      ...enrolled.student,
      samples:
        enrolled.sync_bundle?.dataset?.[enrolled.student.roll_no] || collectedSamples,
    });
    window.frsCloud?.saveStudentEmbeddingsToCloud?.({
      ...enrolled.student,
      descriptors: nextEmbeddings[enrolled.student.roll_no],
    });

    showToast(`Enrolled ${enrolled.student.name} (${collectedDescriptors.length} 128-D embeddings).`);
    await loadStudents();
    if (enrollSelect) enrollSelect.value = enrolled.student.roll_no;
  } catch (err) {
    stageLabel.textContent = "Enrollment interrupted";
    setHaarBadge("error", "Capture Stopped");
    showToast(err.message, "error");
  } finally {
    isEnrolling = false;
    submitBtn.disabled = false;
    document.getElementById("capture-enroll-spinner")?.classList.add("hidden");
    document.getElementById("capture-enroll-icon")?.classList.remove("hidden");
    submitLabel.textContent = "Enroll Selected Student";
    if (enrollCameraStream) startHaarDetectionLoop();
  }
});

// ---------------------------------------------------------------------------
// Enrolled Students Table
// ---------------------------------------------------------------------------

async function loadStudents() {
  const tbody = document.getElementById("students-table-body");
  const countLabel = document.getElementById("students-count-label");
  const select = document.getElementById("manual-student-select");
  const overrideSelect = document.getElementById("override-student-select");
  const labSelect = document.getElementById("lab-student-select");
  const reconSelect = document.getElementById("recon-student-select");
  const enrollSelect = document.getElementById("enroll-student-select");
  const attendanceTargetSelect = document.getElementById("attendance-target-student-select");

  try {
    let data = await apiFetch("/api/students");
    let students = data.students || [];
    if (students.length === 0 && (loadSyncBundle()?.students?.length || 0) > 0) {
      const synced = await syncModelToBackendIfNeeded();
      if (synced) {
        data = await apiFetch("/api/students");
        students = data.students || [];
      }
    }
    countLabel.textContent = `${students.length} student${students.length === 1 ? "" : "s"} saved`;

    const optionsHtml =
      `<option value="">Select enrolled student…</option>` +
      students
        .map(
          (s) =>
            `<option value="${s.id}" data-roll="${escapeHtml(s.roll_no)}">${escapeHtml(s.roll_no)} — ${escapeHtml(s.name)} (${escapeHtml(s.section || s.department)})</option>`
        )
        .join("");

    if (select) select.innerHTML = optionsHtml;
    if (overrideSelect) {
      const prevOverride = overrideSelect.value;
      overrideSelect.innerHTML =
        `<option value="">Select enrolled student…</option>` +
        students
          .map(
            (s) =>
              `<option value="${s.id}" data-roll="${escapeHtml(s.roll_no)}">${escapeHtml(s.roll_no)} — ${escapeHtml(s.name)} (${escapeHtml(s.section || s.department)})</option>`
          )
          .join("");
      if (prevOverride && students.some((s) => String(s.id) === String(prevOverride))) {
        overrideSelect.value = prevOverride;
      }
    }
    if (attendanceTargetSelect) {
      const prevTarget = attendanceTargetSelect.value;
      attendanceTargetSelect.innerHTML =
        `<option value="">Select enrolled student…</option>` +
        students
          .filter((s) => Number(s.sample_count || 0) > 0)
          .map(
            (s) =>
              `<option value="${escapeHtml(s.roll_no)}">${escapeHtml(s.name)} (${escapeHtml(s.roll_no)})</option>`
          )
          .join("");
      if (prevTarget && students.some((s) => s.roll_no === prevTarget)) {
        attendanceTargetSelect.value = prevTarget;
      }
    }
    if (enrollSelect) {
      const prevEnroll = enrollSelect.value;
      enrollSelect.innerHTML =
        `<option value="">Select Student to Enroll…</option>` +
        students
          .map((s) => {
            const count = Number(s.sample_count || 0);
            const statusText = count > 0 ? `Enrolled (${count} samples)` : "Pending";
            return `<option value="${escapeHtml(s.roll_no)}" data-name="${escapeHtml(s.name)}" data-section="${escapeHtml(s.section || "")}">${escapeHtml(s.name)} (${escapeHtml(s.roll_no)}) — ${statusText}</option>`;
          })
          .join("");
      if (prevEnroll && students.some((s) => s.roll_no === prevEnroll)) {
        enrollSelect.value = prevEnroll;
      }
    }
    if (labSelect) {
      const prev = labSelect.value;
      labSelect.innerHTML =
        `<option value="">Select enrolled student…</option>` +
        students
          .map(
            (s) =>
              `<option value="${escapeHtml(s.roll_no)}" data-samples="${Number(s.sample_count || 0)}">${escapeHtml(s.roll_no)} — ${escapeHtml(s.name)} (${Number(s.sample_count || 0)} samples)</option>`
          )
          .join("");
      if (prev && students.some((s) => s.roll_no === prev)) {
        labSelect.value = prev;
      }
    }
    if (reconSelect) {
      const prevRecon = reconSelect.value;
      reconSelect.innerHTML =
        `<option value="">Select enrolled student…</option>` +
        students
          .map(
            (s) =>
              `<option value="${escapeHtml(s.roll_no)}" data-samples="${Number(s.sample_count || 0)}">${escapeHtml(s.roll_no)} — ${escapeHtml(s.name)} (${Number(s.sample_count || 0)} samples)</option>`
          )
          .join("");
      if (prevRecon && students.some((s) => s.roll_no === prevRecon)) {
        reconSelect.value = prevRecon;
      }
    }

    if (students.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="6" class="px-4 py-8 text-center text-xs text-slate-500">
            No students enrolled yet. Fill in Name, Roll Number &amp; Section, then click "Capture &amp; Enroll".
          </td>
        </tr>`;
      return;
    }

    const bundleDataset = loadSyncBundle()?.dataset || {};
    const bundleEmbeddings = loadLocalEmbeddingsMap();
    const expandedRolls = window.__expandedSampleRolls || new Set();
    window.__expandedSampleRolls = expandedRolls;

    tbody.innerHTML = students
      .map((s) => {
        const rollKey = String(s.roll_no || "").trim().toUpperCase();
        const storedSamples = Array.isArray(bundleDataset[rollKey]) ? bundleDataset[rollKey] : [];
        const storedEmbeddings = Array.isArray(bundleEmbeddings[rollKey]) ? bundleEmbeddings[rollKey] : [];
        const count = Number(s.sample_count ?? storedSamples.length ?? 0);
        const embBadge =
          storedEmbeddings.length > 0
            ? ` <span class="ml-1 rounded-full bg-indigo-500/15 px-2 py-0.5 font-mono-math text-[10px] font-semibold text-indigo-300 ring-1 ring-indigo-500/30">${storedEmbeddings.length} 128-D</span>`
            : "";
        const statusBadge =
          count > 0
            ? `<span class="rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono-math text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/30">Enrolled — ${count} samples</span>${embBadge}`
            : `<span class="rounded-full bg-amber-500/15 px-2.5 py-0.5 font-mono-math text-xs font-semibold text-amber-300 ring-1 ring-amber-500/30">Pending</span>${embBadge}`;
        const isExpanded = expandedRolls.has(rollKey);
        const thumbsHtml =
          storedSamples.length > 0
            ? storedSamples
                .map(
                  (src, idx) => `
                  <div class="group relative overflow-hidden rounded-lg border border-slate-700/70 bg-slate-950">
                    <img src="${src}" alt="${escapeHtml(s.name)} sample ${idx + 1}" class="h-16 w-16 object-cover pixelated" />
                    <button
                      type="button"
                      data-delete-sample-roll="${escapeHtml(rollKey)}"
                      data-delete-sample-idx="${idx}"
                      title="Delete Sample #${idx + 1}"
                      class="absolute right-0.5 top-0.5 rounded bg-rose-600/90 px-1.5 py-0.5 text-[10px] font-bold text-white opacity-90 transition hover:bg-rose-500"
                    >
                      ×
                    </button>
                    <span class="block bg-slate-900/90 py-0.5 text-center font-mono-math text-[9px] text-slate-300">#${idx + 1}</span>
                  </div>`
                )
                .join("")
            : `<p class="text-xs text-slate-400">No stored face thumbnails cached for ${escapeHtml(rollKey)}. Click Re-enroll to capture samples.</p>`;

        return `
        <tr class="hover:bg-slate-800/40">
          <td class="px-4 py-3 font-mono-math text-xs text-indigo-300">${escapeHtml(s.roll_no)}</td>
          <td class="px-4 py-3 font-medium text-white">${escapeHtml(s.name)}</td>
          <td class="px-4 py-3 font-mono-math text-xs text-sky-300">${escapeHtml(s.section || "—")}</td>
          <td class="px-4 py-3">${statusBadge}</td>
          <td class="px-4 py-3 text-xs text-slate-400">${escapeHtml(s.created_at || "")}</td>
          <td class="px-4 py-3 text-right">
            <div class="inline-flex flex-wrap items-center justify-end gap-2">
              <button
                type="button"
                data-add-samples-roll="${escapeHtml(rollKey)}"
                data-add-samples-name="${escapeHtml(s.name)}"
                data-add-samples-section="${escapeHtml(s.section || "")}"
                class="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-300 transition hover:bg-emerald-500/20"
              >
                Add More Samples
              </button>
              <button
                type="button"
                data-view-samples-roll="${escapeHtml(rollKey)}"
                class="rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 text-xs font-medium text-sky-300 transition hover:bg-sky-500/20"
              >
                ${isExpanded ? "Hide Samples" : "View Samples"}
              </button>
              <button
                type="button"
                data-reenroll-roll="${escapeHtml(s.roll_no)}"
                data-reenroll-name="${escapeHtml(s.name)}"
                class="rounded-lg border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-1 text-xs font-medium text-indigo-300 transition hover:bg-indigo-500/20"
              >
                Re-enroll
              </button>
              <button
                type="button"
                data-delete-roll="${escapeHtml(s.roll_no)}"
                data-delete-name="${escapeHtml(s.name)}"
                class="rounded-lg border border-rose-500/25 bg-rose-500/10 px-2.5 py-1 text-xs font-medium text-rose-300 transition hover:bg-rose-500/20"
              >
                Delete
              </button>
            </div>
          </td>
        </tr>
        <tr data-samples-drawer="${escapeHtml(rollKey)}" class="${isExpanded ? "" : "hidden"} bg-slate-950/60">
          <td colspan="6" class="px-4 py-4">
            <div class="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <p class="text-xs font-semibold text-white">
                  Stored Face Samples — ${escapeHtml(s.name)} (${escapeHtml(rollKey)})
                </p>
                <p class="text-[11px] text-slate-400">
                  Showing ${storedSamples.length} stored thumbnail(s) · Database count: ${count}
                </p>
              </div>
              <div class="flex items-center gap-2">
                <button
                  type="button"
                  data-reenroll-roll="${escapeHtml(s.roll_no)}"
                  data-reenroll-name="${escapeHtml(s.name)}"
                  class="rounded-lg border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-1 text-xs font-medium text-indigo-300 transition hover:bg-indigo-500/20"
                >
                  Re-enroll
                </button>
                <button
                  type="button"
                  data-delete-roll="${escapeHtml(s.roll_no)}"
                  data-delete-name="${escapeHtml(s.name)}"
                  class="rounded-lg border border-rose-500/25 bg-rose-500/10 px-2.5 py-1 text-xs font-medium text-rose-300 transition hover:bg-rose-500/20"
                >
                  Delete Student
                </button>
              </div>
            </div>
            <div class="flex flex-wrap gap-2.5">
              ${thumbsHtml}
            </div>
          </td>
        </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-add-samples-roll]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (isEnrolling) return;
        const rollKey = btn.getAttribute("data-add-samples-roll") || "";
        const name = btn.getAttribute("data-add-samples-name") || rollKey;
        const section = btn.getAttribute("data-add-samples-section") || "";
        if (!rollKey) return;

        if (enrollSelect) {
          enrollSelect.value = rollKey;
          enrollSelect.dispatchEvent(new Event("change"));
        }

        const camOk = await startEnrollCamera();
        if (!camOk) return;
        document.getElementById("enroll-camera-card")?.scrollIntoView({
          behavior: "smooth",
          block: "center",
        });

        const progressCard = document.getElementById("enroll-progress-card");
        const stageLabel = document.getElementById("enroll-stage-label");
        const sampleCounter = document.getElementById("enroll-sample-counter");
        const progressBar = document.getElementById("enroll-progress-bar");

        isEnrolling = true;
        btn.disabled = true;
        stopHaarDetectionLoop();
        progressCard?.classList.remove("hidden");
        if (progressBar) progressBar.style.width = "0%";
        if (sampleCounter) sampleCounter.textContent = `0 / ${INCREMENTAL_SAMPLE_COUNT}`;
        if (stageLabel) stageLabel.textContent = `Loading Face Engine for ${name}…`;

        const newDescriptors = [];
        let attempts = 0;
        try {
          await window.frsFaceEngine?.ensureLoaded?.();
          const existingMap = loadLocalEmbeddingsMap();
          const priorVecs = Array.isArray(existingMap[rollKey]) ? existingMap[rollKey] : [];

          while (newDescriptors.length < INCREMENTAL_SAMPLE_COUNT && attempts < 50) {
            attempts += 1;
            const cue =
              newDescriptors.length % 2 === 0
                ? "Vary angle slightly (glasses/lighting)"
                : "Turn slightly or nod naturally";
            const res = await window.frsFaceEngine.extractDescriptor(enrollVideo);
            if (!res || !res.descriptor) {
              if (stageLabel) stageLabel.textContent = `${cue} — searching for clear face…`;
              await sleep(160);
              continue;
            }
            if (attempts < 35 && isDescriptorDuplicate(res.descriptor, [...priorVecs, ...newDescriptors], 0.12)) {
              if (stageLabel) stageLabel.textContent = `${cue} — move slightly for a new angle…`;
              await sleep(160);
              continue;
            }
            newDescriptors.push(res.descriptor);
            const c = newDescriptors.length;
            if (progressBar) progressBar.style.width = `${Math.round((c / INCREMENTAL_SAMPLE_COUNT) * 100)}%`;
            if (sampleCounter) sampleCounter.textContent = `${c} / ${INCREMENTAL_SAMPLE_COUNT}`;
            if (stageLabel) stageLabel.textContent = `Captured extra sample ${c} / ${INCREMENTAL_SAMPLE_COUNT}…`;
            drawFaceOverlay(
              { x: res.box.x, y: res.box.y, w: res.box.width, h: res.box.height },
              enrollVideo.videoWidth || 640,
              enrollVideo.videoHeight || 480,
              `Added ${c}/${INCREMENTAL_SAMPLE_COUNT}`
            );
            await sleep(220);
          }

          if (newDescriptors.length === 0) {
            throw new Error("Could not capture clear additional face samples.");
          }

          const merged = mergeDescriptorsCapped(priorVecs, newDescriptors, MAX_DESCRIPTORS_PER_STUDENT);
          const nextEmbeddings = { ...existingMap, [rollKey]: merged };
          const bundle = loadSyncBundle() || {};
          saveSyncBundle({ ...bundle, embeddings: nextEmbeddings });

          await window.frsCloud?.saveStudentEmbeddingsToCloud?.({
            roll_no: rollKey,
            name,
            section,
            descriptors: merged,
          });

          if (stageLabel) stageLabel.textContent = `Added ${newDescriptors.length} samples (Total: ${merged.length} 128-D)`;
          showToast(`Added ${newDescriptors.length} sample(s) for ${name} (Total: ${merged.length} 128-D embeddings).`);
          await loadStudents();
        } catch (err) {
          showToast(err.message || "Failed to add samples.", "error");
        } finally {
          isEnrolling = false;
          btn.disabled = false;
          startHaarDetectionLoop();
        }
      });
    });

    tbody.querySelectorAll("[data-view-samples-roll]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const rollKey = btn.getAttribute("data-view-samples-roll") || "";
        const drawer = tbody.querySelector(`[data-samples-drawer="${CSS.escape(rollKey)}"]`);
        if (!drawer) return;
        const willExpand = drawer.classList.contains("hidden");
        drawer.classList.toggle("hidden", !willExpand);
        if (willExpand) {
          expandedRolls.add(rollKey);
          btn.textContent = "Hide Samples";
        } else {
          expandedRolls.delete(rollKey);
          btn.textContent = "View Samples";
        }
      });
    });

    tbody.querySelectorAll("[data-delete-sample-roll]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const rollKey = btn.getAttribute("data-delete-sample-roll") || "";
        const sampleIdx = Number(btn.getAttribute("data-delete-sample-idx"));
        if (!rollKey || Number.isNaN(sampleIdx)) return;
        if (!window.confirm(`Delete sample #${sampleIdx + 1} for ${rollKey}?`)) {
          return;
        }
        btn.disabled = true;
        try {
          const existingBundle = loadSyncBundle() || {};
          const nextDataset = { ...(existingBundle.dataset || {}) };
          const currentSamples = Array.isArray(nextDataset[rollKey]) ? [...nextDataset[rollKey]] : [];
          if (sampleIdx >= 0 && sampleIdx < currentSamples.length) {
            currentSamples.splice(sampleIdx, 1);
          }
          if (currentSamples.length > 0) {
            nextDataset[rollKey] = currentSamples;
          } else {
            delete nextDataset[rollKey];
          }

          let backendSyncRes = null;
          try {
            backendSyncRes = await apiFetch(
              `/api/students/${encodeURIComponent(rollKey)}/samples/${sampleIdx}`,
              { method: "DELETE" }
            );
          } catch (_) {
            // If /tmp on Vercel had cold-started, re-sync from updated local dataset & force retrain
            backendSyncRes = null;
          }

          const studentObj =
            (backendSyncRes?.students || existingBundle.students || []).find(
              (st) => String(st.roll_no || "").toUpperCase() === rollKey
            ) || { roll_no: rollKey };

          const updatedStudents = (backendSyncRes?.students || existingBundle.students || []).map((st) =>
            String(st.roll_no || "").toUpperCase() === rollKey
              ? { ...st, sample_count: currentSamples.length }
              : st
          );

          saveSyncBundle({
            ...existingBundle,
            students: updatedStudents,
            dataset: backendSyncRes?.sync_bundle?.dataset || nextDataset,
            model_b64: backendSyncRes?.sync_bundle?.model_b64 ?? null,
          });

          if (!backendSyncRes) {
            await syncModelToBackendIfNeeded();
          }

          await window.frsCloud?.saveStudentToCloud?.({
            ...studentObj,
            roll_no: rollKey,
            sample_count: currentSamples.length,
            samples: currentSamples,
          });

          reconCache.clear();
          showToast(`Deleted sample #${sampleIdx + 1} for ${rollKey} and rebuilt PCA model.`);
          await loadStudents();
        } catch (err) {
          showToast(err.message || "Failed to delete sample.", "error");
        } finally {
          btn.disabled = false;
        }
      });
    });

    tbody.querySelectorAll("[data-reenroll-roll]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const roll = btn.getAttribute("data-reenroll-roll") || "";
        const name = btn.getAttribute("data-reenroll-name") || roll;
        if (enrollSelect) {
          enrollSelect.value = roll;
          enrollSelect.dispatchEvent(new Event("change"));
        }
        initFilmstrip();
        const progText = document.getElementById("enroll-progress-text");
        const progBar = document.getElementById("enroll-progress-bar");
        if (progText) progText.textContent = "0 / 20";
        if (progBar) progBar.style.width = "0%";
        document.getElementById("enroll-camera-card")?.scrollIntoView({
          behavior: "smooth",
          block: "center",
        });
        showToast(`Ready to re-enroll ${name} (${roll}). Next capture will replace old samples.`);
      });
    });

    tbody.querySelectorAll("[data-delete-roll]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const roll = btn.getAttribute("data-delete-roll") || "";
        const rollUpper = String(roll).trim().toUpperCase();
        const name = btn.getAttribute("data-delete-name") || rollUpper;
        if (!rollUpper) return;
        if (!window.confirm(`Delete ${name} (${rollUpper}) and all their face samples?`)) {
          return;
        }

        const originalLabel = btn.textContent;
        btn.disabled = true;
        btn.textContent = "Deleting...";

        try {
          // 1. Delete from Firestore first (students + students_embeddings) so cloud never resurrects it
          if (window.frsCloud?.deleteStudentFromCloud) {
            await window.frsCloud.deleteStudentFromCloud(rollUpper);
          }

          // 2. Delete from Flask backend (/tmp SQLite + /dataset + retrain PCA)
          const res = await apiFetch(`/api/students/${encodeURIComponent(rollUpper)}`, {
            method: "DELETE",
          });

          // 3. Purge from all localStorage & in-memory caches
          const existingBundle = loadSyncBundle() || {};
          const nextDataset = { ...(existingBundle.dataset || {}) };
          delete nextDataset[roll];
          delete nextDataset[rollUpper];

          const nextEmbeddings = { ...loadLocalEmbeddingsMap() };
          delete nextEmbeddings[roll];
          delete nextEmbeddings[rollUpper];
          saveLocalEmbeddingsMap(nextEmbeddings);

          const nextStudents = (
            Array.isArray(res?.students) ? res.students : existingBundle.students || []
          ).filter((st) => String(st.roll_no || "").trim().toUpperCase() !== rollUpper);

          saveSyncBundle({
            ...existingBundle,
            students: nextStudents,
            dataset: res?.sync_bundle?.dataset || nextDataset,
            embeddings: nextEmbeddings,
            model_b64: res?.sync_bundle?.model_b64 ?? null,
          });

          reconCache.clear();
          window.__expandedSampleRolls?.delete(rollUpper);
          multiFaceTracks = [];
          seenAlreadyMarked.delete(rollUpper);
          if (String(currentMatchedStudent?.roll_no || "").toUpperCase() === rollUpper) {
            currentMatchedStudent = null;
          }
          if (String(lastConfirmedFace?.roll_no || "").toUpperCase() === rollUpper) {
            lastConfirmedFace = null;
          }
          if (attendanceTargetSelectEl && String(attendanceTargetSelectEl.value || "").toUpperCase() === rollUpper) {
            attendanceTargetSelectEl.value = "";
          }

          // 4. Refresh UI directly from updated cloud/local state
          if (window.frsCloud?.loadAllFromCloud) {
            await window.frsCloud.loadAllFromCloud();
          }

          showToast(`${name} (${rollUpper}) permanently deleted.`);
          window.dispatchEvent(new CustomEvent("frs-dataset-changed", { detail: { action: "delete", roll: rollUpper } }));
          await loadStudents();
          await loadReviewAttendance();
          await loadMathLab();
        } catch (err) {
          const detail = [err?.code, err?.status, err?.message].filter(Boolean).join(" · ");
          showToast(detail || "Failed to delete student.", "error");
        } finally {
          btn.disabled = false;
          btn.textContent = originalLabel;
        }
      });
    });
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" class="px-4 py-6 text-center text-xs text-rose-300">${escapeHtml(err.message)}</td></tr>`;
  }
}

document.getElementById("refresh-students-btn")?.addEventListener("click", loadStudents);

// ---------------------------------------------------------------------------
// Take Attendance Tab (PCA Eigenfaces + Bounding Box Overlay + Liveness)
// ---------------------------------------------------------------------------

const videoEl = document.getElementById("attendance-video");
const attendanceOverlay = document.getElementById("attendance-overlay");
const attendanceCameraBadge = document.getElementById("attendance-camera-badge");
const placeholderEl = document.getElementById("camera-placeholder");

function setAttendanceCameraBadge(state, label) {
  if (!attendanceCameraBadge) return;
  const styles = {
    off: "bg-slate-800 text-slate-300 ring-slate-700",
    active: "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30",
    error: "bg-rose-500/15 text-rose-300 ring-rose-500/30",
  };
  attendanceCameraBadge.className = `inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-medium ring-1 ${styles[state] || styles.off}`;
  attendanceCameraBadge.textContent = label;
}
const startSessionBtn = document.getElementById("start-session-btn");
const stopSessionBtn = document.getElementById("stop-session-btn");
const livenessModeSelect = document.getElementById("liveness-mode-select");
const livenessPromptText = document.getElementById("liveness-prompt-text");
const livenessBadge = document.getElementById("liveness-status-badge");
const livenessProgressBar = document.getElementById("liveness-progress-bar");
const nextChallengeBtn = document.getElementById("next-challenge-btn");
const pcaTelemetryEl = document.getElementById("pca-live-telemetry");
const sessionLogEl = document.getElementById("session-activity-log");
const VOICE_STORAGE_KEY = "frs_voice_enabled";

function isVoiceEnabled() {
  try {
    return localStorage.getItem(VOICE_STORAGE_KEY) !== "false";
  } catch (_) {
    return true;
  }
}

function renderVoiceToggle() {
  const btn = document.getElementById("voice-toggle-btn");
  const label = document.getElementById("voice-toggle-label");
  const iconOn = document.getElementById("voice-icon-on");
  const iconOff = document.getElementById("voice-icon-off");
  if (!btn) return;

  const enabled = isVoiceEnabled();
  btn.setAttribute("aria-pressed", String(enabled));
  if (label) label.textContent = enabled ? "Voice: On" : "Voice: Off";
  iconOn?.classList.toggle("hidden", !enabled);
  iconOff?.classList.toggle("hidden", enabled);
  btn.className = enabled
    ? "inline-flex items-center gap-1.5 rounded-xl border border-indigo-200 bg-indigo-50 px-2.5 py-1.5 text-xs font-semibold text-indigo-700 transition hover:bg-indigo-100"
    : "inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-600 transition hover:bg-slate-50 hover:text-slate-900";
}

function speakAttendanceConfirmation(studentName) {
  if (!isVoiceEnabled() || !studentName) return;
  try {
    if (
      typeof window === "undefined" ||
      !("speechSynthesis" in window) ||
      typeof window.SpeechSynthesisUtterance !== "function"
    ) {
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new window.SpeechSynthesisUtterance(`Attendance marked for ${studentName}`);
    utterance.rate = 1.0;
    utterance.pitch = 1.0;
    window.speechSynthesis.speak(utterance);
  } catch (_) {
    // Ignore speechSynthesis errors on unsupported browsers
  }
}

document.getElementById("voice-toggle-btn")?.addEventListener("click", () => {
  const next = !isVoiceEnabled();
  try {
    localStorage.setItem(VOICE_STORAGE_KEY, String(next));
  } catch (_) {}
  if (!next) {
    try {
      window.speechSynthesis?.cancel();
    } catch (_) {}
  }
  renderVoiceToggle();
});

const attendanceCanvas = document.createElement("canvas");

function appendSessionLog(message, tone = "info") {
  if (!sessionLogEl) return;
  if (sessionEventCount === 0) sessionLogEl.innerHTML = "";
  sessionEventCount += 1;
  const now = getLocalTimeStr();
  const colors = {
    marked: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
    dup: "border-sky-500/30 bg-sky-500/10 text-sky-300",
    warn: "border-amber-500/30 bg-amber-500/10 text-amber-300",
    info: "border-slate-800 bg-slate-950/70 text-slate-300",
  };
  const row = document.createElement("div");
  row.className = `rounded-lg border px-3 py-2 ${colors[tone] || colors.info}`;
  row.textContent = `[${now}] ${message}`;
  sessionLogEl.prepend(row);
  while (sessionLogEl.children.length > 20) {
    sessionLogEl.lastChild.remove();
  }
}

function updateLivenessUI(state) {
  if (!state) return;
  if (livenessPromptText && state.prompt) {
    livenessPromptText.textContent = state.prompt;
  }
  if (livenessProgressBar) {
    livenessProgressBar.style.width = `${Math.max(0, Math.min(100, state.progress ?? 0))}%`;
  }
  if (!livenessBadge) return;

  const badgeMap = {
    verified: { cls: "bg-emerald-500/15 text-emerald-700 ring-emerald-500/30", label: "Liveness Verified" },
    turning: { cls: "bg-sky-500/15 text-sky-700 ring-sky-500/30", label: "Monitoring · Moving" },
    awaiting_turn: { cls: "bg-indigo-500/15 text-indigo-700 ring-indigo-500/30", label: "Monitoring" },
    awaiting_blink: { cls: "bg-indigo-500/15 text-indigo-700 ring-indigo-500/30", label: "Monitoring" },
    waiting: { cls: "bg-slate-800 text-slate-300 ring-slate-700", label: "Monitoring" },
    inactive: { cls: "bg-slate-800 text-slate-400 ring-slate-700", label: "Idle" },
  };
  const info = badgeMap[state.stage] || badgeMap.waiting;
  livenessBadge.className = `rounded-full px-2.5 py-0.5 text-[11px] font-medium ring-1 ${info.cls}`;
  livenessBadge.textContent = info.label;
}

const LIVENESS_DEFAULT_PROMPT = "Blink your eyes once or turn your head slightly to verify";
window.livenessVerified = false;

let faceLandmarker = null;
let faceLandmarkerLoading = null;
let faceLandmarkerFailed = false;

async function getFaceLandmarker() {
  if (faceLandmarkerFailed) return null;
  if (faceLandmarker) return faceLandmarker;
  if (faceLandmarkerLoading) return faceLandmarkerLoading;

  faceLandmarkerLoading = (async () => {
    try {
      const vision = await import(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs"
      );
      const fileset = await vision.FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      );
      const modelUrl =
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
      try {
        faceLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: modelUrl, delegate: "GPU" },
          outputFaceBlendshapes: true,
          runningMode: "VIDEO",
          numFaces: 1,
        });
      } catch (_) {
        faceLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: modelUrl, delegate: "CPU" },
          outputFaceBlendshapes: true,
          runningMode: "VIDEO",
          numFaces: 1,
        });
      }
      return faceLandmarker;
    } catch (err) {
      faceLandmarkerFailed = true;
      return null;
    } finally {
      faceLandmarkerLoading = null;
    }
  })();

  return faceLandmarkerLoading;
}

let browserLiveness = {
  challenge: "blink_or_turn",
  prompt: "Start a session to activate Blink / Head-Turn verification",
  baselineCx: null,
  baselineCy: null,
  lastCx: null,
  lastCy: null,
  progress: 0,
  verified: false,
  stage: "inactive",
};

function resetBrowserLiveness(mode = "instant", preferredChallenge = null) {
  window.livenessVerified = false;
  browserLiveness = {
    challenge: preferredChallenge || mode || "blink_or_turn",
    prompt: LIVENESS_DEFAULT_PROMPT,
    baselineCx: null,
    baselineCy: null,
    lastCx: null,
    lastCy: null,
    progress: 0,
    verified: false,
    stage: "waiting",
  };
  updateLivenessUI(browserLiveness);
  // Warm up FaceLandmarker in background without blocking camera startup
  getFaceLandmarker();
  return browserLiveness;
}

function advanceBrowserLiveness(det, video = null) {
  if (!det || !det.detected || !det.box || !det.frame_width || !det.frame_height) {
    return browserLiveness;
  }
  if (browserLiveness.verified) {
    window.livenessVerified = true;
    return browserLiveness;
  }

  // 1. Check real eye blink via MediaPipe FaceLandmarker blendshapes if loaded
  if (faceLandmarker && video && video.readyState >= 2) {
    try {
      const lmRes = faceLandmarker.detectForVideo(video, performance.now());
      const cats = lmRes?.faceBlendshapes?.[0]?.categories || [];
      let blinkLeft = 0;
      let blinkRight = 0;
      for (let i = 0; i < cats.length; i += 1) {
        const name = cats[i].categoryName;
        if (name === "eyeBlinkLeft") blinkLeft = cats[i].score;
        else if (name === "eyeBlinkRight") blinkRight = cats[i].score;
      }
      if (blinkLeft > 0.45 || blinkRight > 0.45) {
        browserLiveness.progress = 100;
        browserLiveness.verified = true;
        browserLiveness.stage = "verified";
        window.livenessVerified = true;
        updateLivenessUI(browserLiveness);
        return browserLiveness;
      }
    } catch (_) {
      // Fall through to bounding-box head turn / motion detector
    }
  }

  // 2. Check head turn & natural motion (also serves as CDN fallback)
  const cx = (det.box.x + det.box.w / 2) / det.frame_width;
  const cy = (det.box.y + det.box.h / 2) / det.frame_height;

  if (browserLiveness.baselineCx === null) {
    browserLiveness.baselineCx = cx;
    browserLiveness.baselineCy = cy;
    browserLiveness.lastCx = cx;
    browserLiveness.lastCy = cy;
    browserLiveness.progress = 10;
    browserLiveness.stage = "waiting";
    updateLivenessUI(browserLiveness);
    return browserLiveness;
  }

  const dx = cx - browserLiveness.baselineCx;
  const stepMotion = Math.hypot(cx - browserLiveness.lastCx, cy - browserLiveness.lastCy);
  browserLiveness.lastCx = cx;
  browserLiveness.lastCy = cy;

  const headTurnPct = (Math.abs(dx) / 0.045) * 100;
  let nextProgress = Math.max(browserLiveness.progress, headTurnPct);
  if (stepMotion > 0.008) {
    nextProgress = Math.max(nextProgress, browserLiveness.progress + 22);
  }

  browserLiveness.progress = Math.min(100, Math.round(nextProgress));
  if (browserLiveness.progress >= 100) {
    browserLiveness.verified = true;
    browserLiveness.stage = "verified";
    window.livenessVerified = true;
  } else if (browserLiveness.progress >= 30) {
    browserLiveness.stage = "turning";
  } else {
    browserLiveness.stage = "waiting";
  }

  updateLivenessUI(browserLiveness);
  return browserLiveness;
}

function clearAttendanceOverlay() {
  if (!attendanceOverlay) return;
  const ctx = attendanceOverlay.getContext("2d");
  ctx?.clearRect(0, 0, attendanceOverlay.width, attendanceOverlay.height);
}

function drawAttendanceOverlays(faces, frameWidth, frameHeight) {
  if (!attendanceOverlay) return;
  const rect = attendanceOverlay.getBoundingClientRect();
  const displayW = Math.max(1, Math.round(rect.width));
  const displayH = Math.max(1, Math.round(rect.height));
  if (attendanceOverlay.width !== displayW || attendanceOverlay.height !== displayH) {
    attendanceOverlay.width = displayW;
    attendanceOverlay.height = displayH;
  }

  const ctx = attendanceOverlay.getContext("2d");
  ctx.clearRect(0, 0, displayW, displayH);
  if (!faces || !faces.length || !frameWidth || !frameHeight) return;

  const scale = Math.max(displayW / frameWidth, displayH / frameHeight);
  const offsetX = (displayW - frameWidth * scale) / 2;
  const offsetY = (displayH - frameHeight * scale) / 2;

  faces.forEach((face) => {
    const b = face.box;
    // Mirror X coordinate only when front camera (`-scale-x-100`) is active
    const x =
      currentFacingMode === "user"
        ? displayW - ((b.x + b.w) * scale + offsetX)
        : b.x * scale + offsetX;
    const y = b.y * scale + offsetY;
    const w = b.w * scale;
    const h = b.h * scale;

    const distNum = Number(face.distance ?? 0);
    const threshNum = Number(face.threshold ?? 0);
    const distStr = Number.isFinite(distNum) ? distNum.toFixed(2) : "—";
    const threshStr = Number.isFinite(threshNum) ? threshNum.toFixed(2) : "—";
    const cmpOp = distNum > threshNum ? ">" : "<";

    let stroke = "#f43f5e"; // Unknown (red/rose)
    let pillBg = "rgba(244, 63, 94, 0.92)";
    let pillText = "#fff1f2";
    let line1 = "Unknown Face";
    let line2 = `d = ${distStr} ${cmpOp} ${threshStr}`;

    if (face.target_mismatch) {
      stroke = "#f59e0b"; // Amber (Wrong student for Single Student verification)
      pillBg = "rgba(245, 158, 11, 0.94)";
      pillText = "#451a03";
      line1 = `Mismatch: ${face.name} (${face.roll_no})`;
      line2 = `d1 = ${distStr} · Expected ${face.expected_roll_no}`;
    } else if (face.verifying || face.ambiguous) {
      stroke = "#f59e0b"; // Amber (Ambiguous or verifying 3-of-4 frame consensus)
      pillBg = "rgba(245, 158, 11, 0.94)";
      pillText = "#451a03";
      line1 = "Hold still · Verifying...";
      line2 =
        face.d2 !== null && face.d2 !== undefined
          ? `d1 = ${distStr} · d2 = ${Number(face.d2).toFixed(2)}`
          : `d1 = ${distStr} · Stabilizing match`;
    } else if (face.matched) {
      if (face.marked_now) {
        stroke = "#34d399"; // Green (Newly Marked Present)
        pillBg = "rgba(16, 185, 129, 0.92)";
        pillText = "#022c22";
        line1 = `${face.name} (${face.roll_no}) · ${Number(face.confidence).toFixed(1)}%`;
        line2 = `d1 = ${distStr} ${cmpOp} ${threshStr} · Marked Present`;
      } else if (face.saving_now) {
        stroke = "#818cf8"; // Indigo (Saving in flight)
        pillBg = "rgba(99, 102, 241, 0.92)";
        pillText = "#eef2ff";
        line1 = `${face.name} (${face.roll_no}) · Saving…`;
        line2 = `d1 = ${distStr} ${cmpOp} ${threshStr}`;
      } else if (face.save_failed) {
        stroke = "#f87171"; // Red (Write failed — never label Already Marked)
        pillBg = "rgba(220, 38, 38, 0.92)";
        pillText = "#fef2f2";
        line1 = `${face.name} (${face.roll_no}) · Save failed — retry`;
        line2 = `d1 = ${distStr} ${cmpOp} ${threshStr}`;
      } else if (face.already_marked) {
        stroke = "#14b8a6"; // Teal/Green (Verified Already Marked Today)
        pillBg = "rgba(20, 184, 166, 0.92)";
        pillText = "#042f2e";
        line1 = `${face.name} (${face.roll_no}) · Attendance Already Marked`;
        line2 = `d1 = ${distStr} ${cmpOp} ${threshStr}`;
      } else {
        stroke = "#38bdf8"; // Sky (Matched, awaiting liveness)
        pillBg = "rgba(56, 189, 248, 0.92)";
        pillText = "#082f49";
        line1 = `${face.name} (${face.roll_no}) · ${Number(face.confidence).toFixed(1)}%`;
        line2 = `d1 = ${distStr} ${cmpOp} ${threshStr} · Verify Liveness`;
      }
    }

    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x, y, w, h);

    // Draw crisp label card above (or below if near top edge)
    ctx.font = "600 12px 'Inter', sans-serif";
    const w1 = ctx.measureText(line1).width;
    ctx.font = "500 11px 'JetBrains Mono', monospace";
    const w2 = ctx.measureText(line2).width;
    const boxW = Math.max(w1, w2) + 18;
    const boxH = 40;
    const labelX = Math.max(6, Math.min(displayW - boxW - 6, x));
    const labelY = y - boxH - 6 >= 6 ? y - boxH - 6 : Math.min(displayH - boxH - 6, y + h + 6);

    ctx.fillStyle = pillBg;
    ctx.beginPath();
    if (ctx.roundRect) {
      ctx.roundRect(labelX, labelY, boxW, boxH, 7);
    } else {
      ctx.rect(labelX, labelY, boxW, boxH);
    }
    ctx.fill();

    ctx.fillStyle = pillText;
    ctx.font = "600 12px 'Inter', sans-serif";
    ctx.fillText(line1, labelX + 9, labelY + 16);
    ctx.font = "500 11px 'JetBrains Mono', monospace";
    ctx.fillText(line2, labelX + 9, labelY + 32);
  });
}

function grabAttendanceFrameUrl(targetWidth = 320, targetHeight = 240, quality = 0.6) {
  if (!videoEl || !videoEl.videoWidth || !videoEl.videoHeight) return null;
  attendanceCanvas.width = targetWidth;
  attendanceCanvas.height = targetHeight;
  const ctx = attendanceCanvas.getContext("2d");
  ctx.drawImage(videoEl, 0, 0, targetWidth, targetHeight);
  return attendanceCanvas.toDataURL("image/jpeg", quality);
}

let attendanceScanMode = "auto";
const modeAutoBtn = document.getElementById("mode-auto-btn");
const modeSingleBtn = document.getElementById("mode-single-btn");
const singleStudentPicker = document.getElementById("single-student-picker");
const attendanceTargetSelectEl = document.getElementById("attendance-target-student-select");

function setAttendanceScanMode(mode) {
  attendanceScanMode = mode === "single" ? "single" : "auto";
  const isAuto = attendanceScanMode === "auto";
  if (modeAutoBtn) {
    modeAutoBtn.className = isAuto
      ? "rounded-md bg-gradient-to-r from-blue-700 to-indigo-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition"
      : "rounded-md px-3 py-1.5 text-xs font-semibold text-slate-600 transition hover:text-slate-900";
  }
  if (modeSingleBtn) {
    modeSingleBtn.className = !isAuto
      ? "rounded-md bg-gradient-to-r from-blue-700 to-indigo-600 px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition"
      : "rounded-md px-3 py-1.5 text-xs font-semibold text-slate-600 transition hover:text-slate-900";
  }
  singleStudentPicker?.classList.toggle("hidden", isAuto);
}

modeAutoBtn?.addEventListener("click", () => setAttendanceScanMode("auto"));
modeSingleBtn?.addEventListener("click", () => setAttendanceScanMode("single"));

function resetAttendanceRecognitionState(message = "Face Space: awaiting face") {
  currentMatchedStudent = null;
  recognitionHistory = [];
  multiFaceTracks = [];
  lastConfirmedFace = null;
  lastFaceCenterX = null;
  clearAttendanceOverlay();
  if (pcaTelemetryEl && message) {
    pcaTelemetryEl.textContent = message;
  }
}

// Multi-face spatial track buffers for 4-of-5 frame consensus & single-mark guards
let multiFaceTracks = []; // [{ id, cx, cy, history: [{ key, result }], lastConfirmed }]
let nextTrackId = 1;
let markInFlight = false;
let autoMarkCooldownUntil = 0;
let lastAutoMarkedRoll = null;
const AUTO_MARK_COOLDOWN_MS = 3500;
let lastMissingEmbeddingCount = 0;

function isValidDescriptor128(vec) {
  if (!Array.isArray(vec) || vec.length !== 128) return false;
  for (let i = 0; i < 128; i++) {
    const n = Number(vec[i]);
    if (!Number.isFinite(n)) return false;
  }
  return true;
}

const embThresholdSlider = document.getElementById("embedding-threshold-slider");
const embThresholdValueEl = document.getElementById("embedding-threshold-value");
if (embThresholdSlider) {
  embThresholdSlider.value = String(EMBEDDING_DISTANCE_THRESHOLD);
  if (embThresholdValueEl) embThresholdValueEl.textContent = EMBEDDING_DISTANCE_THRESHOLD.toFixed(2);
  embThresholdSlider.addEventListener("input", () => {
    const val = Number(embThresholdSlider.value);
    if (Number.isFinite(val)) {
      EMBEDDING_DISTANCE_THRESHOLD = Math.max(0.42, Math.min(0.54, val));
      if (embThresholdValueEl) embThresholdValueEl.textContent = EMBEDDING_DISTANCE_THRESHOLD.toFixed(2);
    }
  });
}

function getEnrolledEmbeddingBank() {
  const bundle = loadSyncBundle() || {};
  const students = Array.isArray(bundle.students) ? bundle.students : [];
  const embeddingsMap = loadLocalEmbeddingsMap();
  const studentByRoll = new Map();
  students.forEach((s) => {
    const r = normRoll(s.roll_no || s.roll_number);
    if (r) studentByRoll.set(r, s);
  });

  const bank = [];
  const validRolls = new Set();
  Object.entries(embeddingsMap).forEach(([rollRaw, vecs]) => {
    const roll = normRoll(rollRaw);
    const validVecs = Array.isArray(vecs)
      ? vecs.filter(isValidDescriptor128).map((v) => v.map((n) => Number(n)))
      : [];
    if (!roll || validVecs.length === 0) return;

    const centroid = new Array(128).fill(0);
    for (let i = 0; i < validVecs.length; i++) {
      for (let j = 0; j < 128; j++) centroid[j] += validVecs[i][j];
    }
    for (let j = 0; j < 128; j++) centroid[j] /= validVecs.length;
    const normCentroid = window.frsFaceEngine?.l2Normalize
      ? window.frsFaceEngine.l2Normalize(centroid)
      : centroid;
    if (!isValidDescriptor128(normCentroid)) return;

    const st = studentByRoll.get(roll) || {};
    validRolls.add(roll);
    bank.push({
      roll,
      student_id: st.id ?? null,
      name: st.name || roll,
      section: st.section || "",
      vectors: validVecs,
      centroid: normCentroid,
    });
  });

  lastMissingEmbeddingCount = students.reduce((count, s) => {
    const r = normRoll(s.roll_no || s.roll_number);
    return r && !validRolls.has(r) ? count + 1 : count;
  }, 0);

  return bank;
}

function matchEmbedding128D(descriptor, bank, targetRoll = "") {
  const distFn = window.frsFaceEngine?.euclideanDistance;
  const cosFn = window.frsFaceEngine?.cosineSimilarity;
  const threshold = EMBEDDING_DISTANCE_THRESHOLD;

  if (!distFn || !cosFn || !bank.length || !isValidDescriptor128(descriptor)) {
    return {
      matched: false,
      ambiguous: false,
      roll_no: null,
      name: "Unknown",
      d1: 9.99,
      d2: null,
      cos: 0,
      confidence: 0,
      threshold,
      studentsLoaded: bank.length,
    };
  }

  const scored = bank
    .map((entry) => {
      const dists = entry.vectors
        .map((v) => distFn(descriptor, v))
        .filter((d) => Number.isFinite(d))
        .sort((a, b) => a - b);
      if (dists.length === 0) return null;
      const topK = Math.min(3, dists.length);
      let topSum = 0;
      for (let i = 0; i < topK; i++) topSum += dists[i];
      const top3Mean = topSum / topK;
      const dCentroid = distFn(descriptor, entry.centroid);
      if (!Number.isFinite(dCentroid)) return null;
      const combinedDist = 0.55 * dCentroid + 0.45 * top3Mean;
      const cosSim = cosFn(descriptor, entry.centroid);
      if (!Number.isFinite(combinedDist) || !Number.isFinite(cosSim)) return null;
      return { entry, dist: combinedDist, cos: cosSim };
    })
    .filter(Boolean);

  if (scored.length === 0) {
    return {
      matched: false,
      ambiguous: false,
      roll_no: null,
      name: "Unknown",
      d1: 9.99,
      d2: null,
      cos: 0,
      confidence: 0,
      threshold,
      studentsLoaded: bank.length,
    };
  }

  scored.sort((a, b) => a.dist - b.dist);
  const best = scored[0];
  const runnerUp = scored.length >= 2 ? scored[1] : null;

  const cosSorted = [...scored].sort((a, b) => b.cos - a.cos);
  const cosBest = cosSorted[0];

  const d1 = best.dist;
  const d2 = runnerUp ? runnerUp.dist : null;
  const cos1 = best.cos;

  const distOk = d1 <= threshold;
  const cosOk = cosBest.entry.roll === best.entry.roll && cos1 >= EMBEDDING_COSINE_MIN;
  const marginOk = d2 === null || d2 - d1 >= EMBEDDING_MARGIN_MIN;

  const matched = Boolean(distOk && cosOk && marginOk);
  const ambiguous = Boolean(distOk && (!cosOk || !marginOk));

  const confRaw = Math.max(0, Math.min(99.9, 100 * (1 - d1 / (threshold * 1.45))));
  const confidence = Number(confRaw.toFixed(1));
  const targetMismatch = Boolean(matched && targetRoll && best.entry.roll !== targetRoll);

  return {
    matched,
    ambiguous,
    target_mismatch: targetMismatch,
    expected_roll_no: targetMismatch ? targetRoll : undefined,
    roll_no: matched ? best.entry.roll : null,
    roll_number: matched ? best.entry.roll : null,
    student_id: matched ? best.entry.student_id : null,
    name: matched ? best.entry.name : "Unknown",
    section: matched ? best.entry.section : "",
    distance: Number(d1.toFixed(2)),
    d1: Number(d1.toFixed(2)),
    d2: d2 !== null ? Number(d2.toFixed(2)) : null,
    cos: Number(cos1.toFixed(2)),
    confidence,
    threshold: Number(threshold.toFixed(2)),
    studentsLoaded: bank.length,
  };
}

function assignTrackForFace(cx, cy) {
  let bestTrack = null;
  let bestDist = 0.25; // > 25% frame width shift clears/splits track
  for (const tr of multiFaceTracks) {
    if (tr._matchedThisTick) continue;
    const d = Math.hypot(cx - tr.cx, cy - tr.cy);
    if (d <= bestDist) {
      bestDist = d;
      bestTrack = tr;
    }
  }
  if (bestTrack) {
    bestTrack.cx = cx;
    bestTrack.cy = cy;
    bestTrack._matchedThisTick = true;
    return bestTrack;
  }
  const created = {
    id: nextTrackId++,
    cx,
    cy,
    history: [],
    lastConfirmed: null,
    _matchedThisTick: true,
  };
  multiFaceTracks.push(created);
  return created;
}

async function runAttendanceTick() {
  if (!attendanceCameraStream || !attendanceSessionToken || isRecognizing) return;
  const targetRoll =
    attendanceScanMode === "single" ? (attendanceTargetSelectEl?.value || "").trim().toUpperCase() : "";
  if (attendanceScanMode === "single" && !targetRoll) {
    resetAttendanceRecognitionState("Select a student to start Single-Student verification.");
    return;
  }

  isRecognizing = true;
  const seq = ++recognitionSeq;

  try {
    // 1. Capture a brand-new frame from live <video> onto an offscreen canvas every tick
    const freshFrameCanvas = captureFreshVideoCanvas(videoEl);
    if (!freshFrameCanvas) {
      multiFaceTracks = [];
      resetAttendanceRecognitionState();
      return;
    }

    const frameW = freshFrameCanvas.width || videoEl.videoWidth || 640;
    const frameH = freshFrameCanvas.height || videoEl.videoHeight || 480;

    // 2. Run in-browser 128-D multi-face extraction
    if (!window.frsFaceEngine) {
      resetAttendanceRecognitionState("128-D Face Engine not loaded.");
      return;
    }
    const extractedFaces = await window.frsFaceEngine.extractAllDescriptors(freshFrameCanvas);
    if (!attendanceCameraStream || !attendanceSessionToken || seq !== recognitionSeq) return;

    const bank = getEnrolledEmbeddingBank();
    if (bank.length === 0) {
      multiFaceTracks = [];
      resetAttendanceRecognitionState("No 128-D student embeddings loaded — enroll a student first.");
      return;
    }

    if (!extractedFaces || extractedFaces.length === 0) {
      multiFaceTracks = [];
      lastAutoMarkedRoll = null;
      const missingNote =
        lastMissingEmbeddingCount > 0
          ? ` · ${lastMissingEmbeddingCount} student${lastMissingEmbeddingCount === 1 ? "" : "s"} need 128-D re-enroll`
          : "";
      resetAttendanceRecognitionState(`No clear face detected · ${bank.length} students loaded${missingNote}`);
      return;
    }

    // Primary face drives Anti-Spoofing Liveness Check
    const primaryBox = {
      x: extractedFaces[0].box.x,
      y: extractedFaces[0].box.y,
      w: extractedFaces[0].box.width,
      h: extractedFaces[0].box.height,
    };
    const livenessState = advanceBrowserLiveness(
      { detected: true, box: primaryBox, frame_width: frameW, frame_height: frameH },
      videoEl
    );

    multiFaceTracks.forEach((tr) => {
      tr._matchedThisTick = false;
    });

    const todayLocal = getTodayLocalAttendance();
    const displayFaces = [];
    const newlyMarked = [];

    for (let i = 0; i < extractedFaces.length; i++) {
      const ext = extractedFaces[i];
      const box = {
        x: ext.box.x,
        y: ext.box.y,
        w: ext.box.width,
        h: ext.box.height,
      };
      const cx = (box.x + box.w / 2) / Math.max(1, frameW);
      const cy = (box.y + box.h / 2) / Math.max(1, frameH);
      const track = assignTrackForFace(cx, cy);

      const matchRes = matchEmbedding128D(ext.descriptor, bank, targetRoll);
      const candidateKey =
        matchRes.matched && !matchRes.target_mismatch
          ? String(matchRes.roll_no).toUpperCase()
          : matchRes.ambiguous
            ? "ambiguous"
            : "unknown";

      track.history.push({ key: candidateKey, result: { ...matchRes, box } });
      if (track.history.length > 5) {
        track.history = track.history.slice(-5);
      }

      // Require 4 out of last 5 frames to agree on the exact same roll_number
      const counts = new Map();
      track.history.forEach((entry) => {
        counts.set(entry.key, (counts.get(entry.key) || 0) + 1);
      });

      let consensusKey = null;
      for (const [key, count] of counts.entries()) {
        if (count >= 4) {
          consensusKey = key;
          break;
        }
      }

      let displayFace;
      if (consensusKey && consensusKey !== "unknown" && consensusKey !== "ambiguous") {
        const latestMatch =
          [...track.history].reverse().find((e) => e.key === consensusKey)?.result || matchRes;
        displayFace = { ...latestMatch, box };
        track.lastConfirmed = displayFace;
      } else if (consensusKey === "unknown") {
        track.lastConfirmed = null;
        displayFace = { ...matchRes, box, verifying: false, ambiguous: false, matched: false };
      } else {
        displayFace = {
          ...matchRes,
          box,
          verifying: true,
          matched: false,
        };
      }

      if (i === 0) {
        currentMatchedStudent = displayFace.matched
          ? {
              roll_no: displayFace.roll_no,
              name: displayFace.name,
              confidence: displayFace.confidence,
              distance: displayFace.distance,
            }
          : null;
      }

      if (displayFace.matched && !displayFace.target_mismatch) {
        const confirmedRoll = normRoll(displayFace.roll_no);
        if (!confirmedRoll) {
          displayFace.matched = false;
          displayFaces.push(displayFace);
          continue;
        }
        const todayIST = getLocalDateStr();
        const locallyMarked = todayLocal.some(
          (r) =>
            String(r.date || "").trim().slice(0, 10) === todayIST &&
            normRoll(r.roll_no || r.roll_number) === confirmedRoll &&
            String(r.status || "").toLowerCase() === "present"
        );
        if (locallyMarked) {
          displayFace.already_marked = true;
        }

        const nowMs = Date.now();
        const isStrictSingleMismatch =
          attendanceScanMode === "single" && (!targetRoll || confirmedRoll !== targetRoll);
        const blockedByPreviousStudent =
          lastAutoMarkedRoll !== null && lastAutoMarkedRoll !== confirmedRoll;
        const canAutoMark =
          (livenessState.verified || window.livenessVerified) &&
          !displayFace.already_marked &&
          !isStrictSingleMismatch &&
          !blockedByPreviousStudent &&
          !markInFlight &&
          nowMs >= autoMarkCooldownUntil;

        if (canAutoMark) {
          const submitRoll = attendanceScanMode === "single" ? targetRoll : confirmedRoll;
          markInFlight = true;
          displayFace.saving_now = true;
          try {
            const markRes = await apiFetch("/api/attendance/mark", {
              method: "POST",
              body: JSON.stringify({
                roll_no: submitRoll,
                confidence: displayFace.confidence,
                status: "Present",
              }),
            });
            displayFace.saving_now = false;
            if (markRes?.alreadyMarked === true) {
              displayFace.already_marked = true;
              displayFace.marked_now = false;
              if (markRes.record) {
                upsertLocalAttendanceRecords([markRes.record], false);
              }
            } else if (markRes?.marked === true && markRes?.record) {
              markRes.record.distance = displayFace.distance;
              newlyMarked.push(markRes.record);
              displayFace.marked_now = true;
              displayFace.already_marked = true;
              autoMarkCooldownUntil = Date.now() + AUTO_MARK_COOLDOWN_MS;
              lastAutoMarkedRoll = submitRoll;
              // Reset liveness so another face cannot auto-mark off an already-open verified flag
              const mode = livenessModeSelect?.value || "instant";
              if (mode !== "instant") {
                resetBrowserLiveness(mode, mode === "blink" ? null : "turn_left");
              }
            } else {
              displayFace.save_failed = true;
              appendSessionLog(`Save failed for ${submitRoll} — retry`, "error");
            }
            if (markRes?.summary) renderReviewSummary(markRes.summary);
          } catch (markErr) {
            displayFace.saving_now = false;
            displayFace.save_failed = true;
            const errMsg = String(markErr?.message || "Save failed — retry");
            appendSessionLog(`Save failed for ${submitRoll}: ${errMsg}`, "error");
            showToast(`Attendance save failed: ${errMsg}`, "error");
          } finally {
            markInFlight = false;
          }
        }

        if (
          displayFace.already_marked &&
          !displayFace.marked_now &&
          !seenAlreadyMarked.has(confirmedRoll)
        ) {
          seenAlreadyMarked.add(confirmedRoll);
          appendSessionLog(
            `${displayFace.name} (${confirmedRoll}) already marked today · d1 = ${displayFace.d1.toFixed(2)}`,
            "dup"
          );
        }
      }

      displayFaces.push(displayFace);
    }

    // Drop tracks for faces that left the frame
    multiFaceTracks = multiFaceTracks.filter((tr) => tr._matchedThisTick);

    drawAttendanceOverlays(displayFaces, frameW, frameH);

    const primaryDisplay = displayFaces[0];
    if (primaryDisplay) {
      const d1Str = primaryDisplay.d1 !== undefined ? primaryDisplay.d1.toFixed(2) : "—";
      const d2Str =
        primaryDisplay.d2 !== null && primaryDisplay.d2 !== undefined
          ? primaryDisplay.d2.toFixed(2)
          : "—";
      const cosStr = primaryDisplay.cos !== undefined ? primaryDisplay.cos.toFixed(2) : "—";
      const labelName = primaryDisplay.matched
        ? primaryDisplay.name
        : primaryDisplay.verifying
          ? "Verifying"
          : "Unknown";
      const missingNote =
        lastMissingEmbeddingCount > 0
          ? ` · ${lastMissingEmbeddingCount} student${lastMissingEmbeddingCount === 1 ? "" : "s"} need 128-D re-enroll`
          : "";
      pcaTelemetryEl.textContent = `${labelName} · d1=${d1Str} | d2=${d2Str} | cos=${cosStr} | ${bank.length} students loaded${missingNote}`;
    }

    if (newlyMarked.length > 0) {
      upsertLocalAttendanceRecords(newlyMarked, false);
      newlyMarked.forEach((rec) => {
        const roll = normRoll(rec.roll_no || rec.roll_number);
        const distVal = rec.distance;
        const distSuffix =
          distVal !== undefined && distVal !== null ? ` · d = ${Number(distVal).toFixed(2)}` : "";
        logAttendanceMarked(rec);
        showToast(`Marked Present: ${rec.name} (${roll}) — ${Number(rec.confidence || 0).toFixed(1)}%${distSuffix}`);
        appendSessionLog(
          `${rec.name} (${roll}) marked Present · ${Number(rec.confidence || 0).toFixed(1)}%${distSuffix}`,
          "marked"
        );
        speakAttendanceConfirmation(rec.name);
        window.frsCloud?.saveAttendanceToCloud?.(rec);
      });
      renderTodayAttendanceList(getTodayLocalAttendance());
    }
  } catch (err) {
    if (seq === recognitionSeq) {
      pcaTelemetryEl.textContent = err.message;
    }
  } finally {
    isRecognizing = false;
  }
}

async function startAttendanceSession() {
  if (attendanceCameraStream) return;

  if (attendanceScanMode === "single" && !(attendanceTargetSelectEl?.value || "").trim()) {
    showToast("Please select a student from the dropdown first.", "error");
    return;
  }

  clearCameraPlaceholderError(placeholderEl);
  const sessionSpinner = document.getElementById("start-session-spinner");
  const sessionLabel = document.getElementById("start-session-label");
  if (startSessionBtn) startSessionBtn.disabled = true;
  sessionSpinner?.classList.remove("hidden");
  if (sessionLabel) sessionLabel.textContent = "Starting…";

  let cameraAcquired = false;
  try {
    // Call getUserMedia immediately on tap before any cloud/backend awaits so mobile browsers show the prompt
    attendanceCameraStream = await requestMobileCameraStream();
    cameraAcquired = true;
    videoEl.playsInline = true;
    videoEl.muted = true;
    videoEl.autoplay = true;
    videoEl.srcObject = attendanceCameraStream;
    await videoEl.play().catch(() => {});
    videoEl.classList.remove("hidden");
    attendanceOverlay.classList.remove("hidden");
    placeholderEl.classList.add("hidden");
    setAttendanceCameraBadge("active", "Camera Active");

    // Sync cloud dataset/embeddings & ensure 128-D face engine is ready alongside camera startup
    await window.frsFaceEngine?.ensureLoaded?.({
      onStatus: ({ label }) => {
        if (pcaTelemetryEl) pcaTelemetryEl.textContent = label;
      },
    });
    const existingEmbeddings = loadLocalEmbeddingsMap();
    if (!existingEmbeddings || Object.keys(existingEmbeddings).length === 0) {
      await window.frsCloud?.loadAllFromCloud?.();
    }
    const mode = livenessModeSelect?.value || "instant";
    const session = await apiFetch("/api/attendance/session/start", {
      method: "POST",
      body: JSON.stringify({ liveness_mode: mode }),
    });

    attendanceSessionToken = session.session_token;
    seenAlreadyMarked.clear();
    startSessionBtn.disabled = true;
    stopSessionBtn.disabled = false;
    nextChallengeBtn.disabled = false;
    livenessModeSelect.disabled = true;

    const initialLiveness = resetBrowserLiveness(mode, session.challenge);
    appendSessionLog(`Attendance session started — ${initialLiveness.prompt}`, "info");
    showToast("Attendance session started.");

    runAttendanceTick();
    attendanceLoopTimer = setInterval(runAttendanceTick, 280);
  } catch (err) {
    stopAttendanceCamera();
    if (!cameraAcquired) {
      const info = formatCameraErrorInfo(err);
      setAttendanceCameraBadge("error", info.badgeText);
      renderCameraPlaceholderError(placeholderEl, info);
      showToast(info.toastText, "error");
    } else {
      setAttendanceCameraBadge("error", "Session Error");
      showToast(`Could not start session: ${err?.message || "Unknown error"}`, "error");
    }
  } finally {
    sessionSpinner?.classList.add("hidden");
    if (sessionLabel) sessionLabel.textContent = "Start Attendance Session";
    if (!attendanceSessionToken && startSessionBtn) {
      startSessionBtn.disabled = false;
    }
  }
}

function stopAttendanceCamera() {
  if (attendanceLoopTimer) {
    clearInterval(attendanceLoopTimer);
    attendanceLoopTimer = null;
  }
  isRecognizing = false;
  recognitionSeq += 1;
  currentMatchedStudent = null;
  recognitionHistory = [];
  multiFaceTracks = [];
  lastConfirmedFace = null;
  lastFaceCenterX = null;
  clearAttendanceOverlay();

  if (attendanceSessionToken) {
    const token = attendanceSessionToken;
    attendanceSessionToken = null;
    fetch("/api/attendance/session/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_token: token }),
    }).catch(() => {});
  }

  if (attendanceCameraStream) {
    attendanceCameraStream.getTracks().forEach((track) => track.stop());
    attendanceCameraStream = null;
  }
  if (videoEl) {
    videoEl.srcObject = null;
    videoEl.classList.add("hidden");
  }
  attendanceOverlay?.classList.add("hidden");
  placeholderEl?.classList.remove("hidden");
  if (startSessionBtn) startSessionBtn.disabled = false;
  if (stopSessionBtn) stopSessionBtn.disabled = true;
  if (nextChallengeBtn) nextChallengeBtn.disabled = true;
  if (livenessModeSelect) livenessModeSelect.disabled = false;
  setAttendanceCameraBadge("off", "Camera Off");
  window.livenessVerified = false;
  updateLivenessUI({
    stage: "inactive",
    prompt: "Start a session to activate Blink / Head-Turn verification",
    progress: 0,
  });
}

startSessionBtn?.addEventListener("click", startAttendanceSession);
stopSessionBtn?.addEventListener("click", stopAttendanceCamera);

nextChallengeBtn?.addEventListener("click", async () => {
  if (!attendanceSessionToken) return;
  lastAutoMarkedRoll = null;
  autoMarkCooldownUntil = 0;
  const mode = livenessModeSelect?.value || "instant";
  const nextChallenge = browserLiveness.challenge === "turn_left" ? "turn_right" : "turn_left";
  const resetState = resetBrowserLiveness(mode, mode === "blink" ? null : nextChallenge);
  appendSessionLog(`Reset liveness check: ${resetState.prompt}`, "info");
  fetch("/api/attendance/session/next-challenge", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_token: attendanceSessionToken }),
  }).catch(() => {});
});

function renderTodayAttendanceList(records) {
  const list = document.getElementById("today-attendance-list");
  const countLabel = document.getElementById("today-count-label");
  if (!list || !countLabel) return;

  const uniqueToday = Array.from(
    buildPresentMapForDate(records, getLocalDateStr()).values()
  );

  countLabel.textContent = `${uniqueToday.length} entr${uniqueToday.length === 1 ? "y" : "ies"} today`;

  if (uniqueToday.length === 0) {
    list.innerHTML = `
      <p class="rounded-xl border border-slate-800 bg-slate-950/50 px-4 py-8 text-center text-xs text-slate-500">
        No attendance marked today yet.
      </p>`;
    return;
  }

  list.innerHTML = uniqueToday
    .map(
      (r) => `
      <div class="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950/70 px-4 py-3">
        <div>
          <p class="text-sm font-medium text-white">${escapeHtml(r.name)}</p>
          <p class="font-mono-math text-xs text-slate-400">
            ${escapeHtml(r.roll_no || r.roll_number)}${r.section ? ` · ${escapeHtml(r.section)}` : ""} · ${escapeHtml(r.time && r.time !== "—" ? r.time : "--")}
          </p>
        </div>
        <div class="text-right">
          <span class="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300 ring-1 ring-emerald-500/30">
            Present
          </span>
          <p class="mt-1 font-mono-math text-[10px] text-slate-400">
            ${r.confidence != null ? `${Number(r.confidence).toFixed(1)}%` : "Manual"}
          </p>
        </div>
      </div>`
    )
    .join("");
}

async function loadTodayAttendance() {
  // Immediately render cached localStorage records so Marked Today never flickers to 0
  renderTodayAttendanceList(getTodayLocalAttendance());

  try {
    const data = await apiFetch("/api/attendance/today");
    const serverRecords = data.records || [];
    if (serverRecords.length > 0) {
      upsertLocalAttendanceRecords(serverRecords, false);
    }
    renderTodayAttendanceList(getTodayLocalAttendance());
  } catch (err) {
    const list = document.getElementById("today-attendance-list");
    if (list && getTodayLocalAttendance().length === 0) {
      list.innerHTML = `<p class="text-xs text-rose-300">${escapeHtml(err.message)}</p>`;
    }
  }
}

document.getElementById("refresh-today-btn")?.addEventListener("click", loadTodayAttendance);

document.getElementById("manual-attendance-form")?.addEventListener("submit", async (event) => {
  event.preventDefault();
  const select = document.getElementById("manual-student-select");
  if (!select.value) {
    showToast("Please select a student first.", "error");
    return;
  }
  const selectedOpt = select.selectedOptions?.[0];
  const rollNo = normRoll(selectedOpt?.dataset?.roll);
  if (!rollNo) {
    showToast("Selected student is missing a valid roll number.", "error");
    return;
  }
  try {
    const res = await apiFetch("/api/attendance/mark", {
      method: "POST",
      body: JSON.stringify({
        roll_no: rollNo,
        status: "Present",
      }),
    });
    if (res.record) {
      const recRoll = normRoll(res.record.roll_no || res.record.roll_number);
      const alreadyPresentToday = getTodayLocalAttendance().some(
        (r) =>
          normRoll(r.roll_no || r.roll_number) === recRoll &&
          String(r.status || "").toLowerCase() === "present"
      );
      upsertLocalAttendanceRecords([res.record], false);
      logAttendanceMarked(res.record);
      appendSessionLog(
        `${res.record.name} (${res.record.roll_no}) marked Present · Manual`,
        "marked"
      );
      if (!alreadyPresentToday) {
        speakAttendanceConfirmation(res.record.name);
      }
      window.frsCloud?.saveAttendanceToCloud?.(res.record);
    }
    showToast("Attendance marked Present.");
    if (res.summary) renderReviewSummary(res.summary);
    renderTodayAttendanceList(getTodayLocalAttendance());
  } catch (err) {
    showToast(err.message, "error");
  }
});

// ---------------------------------------------------------------------------
// Review Attendance Tab (Single-Day Roster, KPIs, Search, Override Toggle, CSV, PDF)
// ---------------------------------------------------------------------------

function getSelectedReviewDate() {
  const dateInput = document.getElementById("review-date");
  const todayIst = getLocalDateStr();
  if (dateInput && !dateInput.value) {
    dateInput.value = todayIst;
  }
  return (dateInput?.value || todayIst).slice(0, 10);
}

function buildReviewFilterParams() {
  const dateVal = getSelectedReviewDate();
  const qVal = document.getElementById("review-search")?.value.trim() || "";

  const params = new URLSearchParams();
  if (dateVal) params.set("date", dateVal);
  if (qVal) params.set("q", qVal);
  return params;
}

function buildSingleDayRoster(allRecords, studentsList, selectedDate) {
  const students =
    Array.isArray(studentsList) && studentsList.length > 0
      ? studentsList
      : (loadSyncBundle()?.students || []);

  const presentMap = buildPresentMapForDate(allRecords, selectedDate);
  const roster = [];
  const seenRolls = new Set();

  students.forEach((s) => {
    const roll = normRoll(s.roll_no || s.roll_number);
    if (!roll) return;
    seenRolls.add(roll);
    const presentRec = presentMap.get(roll);
    if (presentRec) {
      roster.push({
        ...presentRec,
        student_id: presentRec.student_id ?? s.id ?? "",
        name: presentRec.name || s.name || roll,
        section: presentRec.section || s.section || "",
        department: presentRec.department || s.department || "Mathematics",
        status: "Present",
      });
    } else {
      roster.push({
        id: "",
        student_id: s.id ?? "",
        roll_no: roll,
        roll_number: roll,
        name: s.name || roll,
        section: s.section || "",
        department: s.department || "Mathematics",
        date: selectedDate,
        time: "—",
        confidence: null,
        status: "Absent",
      });
    }
  });

  presentMap.forEach((rec, roll) => {
    if (!seenRolls.has(roll)) {
      roster.push(rec);
    }
  });

  return roster;
}

function renderReviewSummary(summary) {
  if (!summary) return;
  const totalEl = document.getElementById("rev-kpi-total");
  const pctEl = document.getElementById("rev-kpi-today-pct");
  const todaySubEl = document.getElementById("rev-kpi-today-sub");
  const absentEl = document.getElementById("rev-kpi-absent");

  const total = Number(summary.total_students ?? 0);
  const present = Number(summary.present_count ?? summary.today_present_count ?? 0);
  const absent = Number(summary.absent_count ?? Math.max(0, total - present));
  const pct =
    summary.attendance_pct ??
    summary.today_attendance_pct ??
    (total > 0 ? Math.round((present / total) * 1000) / 10 : 0);

  if (totalEl) totalEl.textContent = String(total);
  if (pctEl) pctEl.textContent = `${Number(pct).toFixed(1)}%`;
  if (todaySubEl) todaySubEl.textContent = `${present} / ${total} Present`;
  if (absentEl) absentEl.textContent = String(absent);
}

function filterAttendanceRecords(roster) {
  const qVal = (document.getElementById("review-search")?.value || "").trim().toLowerCase();
  if (!qVal) return roster;
  return roster.filter((r) => {
    const hay = `${r.roll_no || r.roll_number || ""} ${r.name || ""} ${r.section || ""} ${r.department || ""}`.toLowerCase();
    return hay.includes(qVal);
  });
}

function computeLocalReviewSummary(allRecords, studentsList, targetDate = null) {
  const selectedDate = targetDate || getSelectedReviewDate();
  const students =
    Array.isArray(studentsList) && studentsList.length > 0
      ? studentsList
      : (loadSyncBundle()?.students || []);
  const presentMap = buildPresentMapForDate(allRecords, selectedDate);
  const enrolledRolls = students
    .map((s) => normRoll(s.roll_no || s.roll_number))
    .filter(Boolean);
  const totalEnrolled = enrolledRolls.length;
  const presentCount = enrolledRolls.filter((roll) => presentMap.has(roll)).length;
  const absentCount = Math.max(0, totalEnrolled - presentCount);
  const pct = totalEnrolled > 0 ? Math.round((presentCount / totalEnrolled) * 1000) / 10 : 0;

  return {
    total_students: totalEnrolled,
    present_count: presentCount,
    absent_count: absentCount,
    attendance_pct: pct,
    today_present_count: presentCount,
    today_attendance_pct: pct,
  };
}

async function loadReviewAttendance() {
  const tbody = document.getElementById("review-table-body");
  const countLabel = document.getElementById("review-count-label");

  try {
    const selectedDate = getSelectedReviewDate();
    const data = await apiFetch("/api/attendance");
    const serverRecords = data.records || [];
    const mergedRecords = serverRecords.length > 0
      ? upsertLocalAttendanceRecords(serverRecords, false)
      : loadLocalAttendanceRecords();

    if (mergedRecords.length > serverRecords.length) {
      syncModelToBackendIfNeeded();
    }

    const students = loadSyncBundle()?.students || [];
    const roster = buildSingleDayRoster(mergedRecords, students, selectedDate);
    const summary = computeLocalReviewSummary(mergedRecords, students, selectedDate);
    renderReviewSummary(summary);

    const records = filterAttendanceRecords(roster);
    lastReviewRecords = records;
    if (countLabel) {
      countLabel.textContent = `${records.length} student${records.length === 1 ? "" : "s"} · ${selectedDate}`;
    }

    if (records.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="8" class="px-4 py-8 text-center text-xs text-slate-500">
            No students match the current search filter for ${escapeHtml(selectedDate)}.
          </td>
        </tr>`;
      return;
    }

    tbody.innerHTML = records
      .map((r) => {
        const isPresent = String(r.status).toLowerCase() === "present";
        const badgeCls = isPresent
          ? "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30"
          : "bg-rose-500/15 text-rose-300 ring-rose-500/30";
        const toggleBg = isPresent ? "bg-emerald-500" : "bg-rose-500/80";
        const knobPos = isPresent ? "translate-x-5" : "translate-x-0.5";
        const nextStatus = isPresent ? "Absent" : "Present";
        const confText = r.confidence != null ? `${Number(r.confidence).toFixed(1)}%` : "Manual";

        return `
          <tr class="hover:bg-slate-800/40">
            <td class="px-4 py-3 font-mono-math text-xs">${escapeHtml(r.date)}</td>
            <td class="px-4 py-3 font-mono-math text-xs text-slate-400">${escapeHtml(r.time || "—")}</td>
            <td class="px-4 py-3 font-mono-math text-xs text-indigo-300">${escapeHtml(r.roll_no)}</td>
            <td class="px-4 py-3 font-medium text-white">${escapeHtml(r.name)}</td>
            <td class="px-4 py-3 font-mono-math text-xs text-sky-300">${escapeHtml(r.section || r.department)}</td>
            <td class="px-4 py-3 font-mono-math text-xs">${confText}</td>
            <td class="px-4 py-3">
              <span class="rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ${badgeCls}">
                ${escapeHtml(r.status)}
              </span>
            </td>
            <td class="px-4 py-3 text-right">
              <button
                type="button"
                role="switch"
                aria-checked="${isPresent}"
                aria-label="Toggle ${escapeHtml(r.name)} to ${nextStatus}"
                title="Click to mark ${nextStatus}"
                data-toggle-record="${escapeHtml(r.id ?? "")}"
                data-student-id="${escapeHtml(r.student_id ?? "")}"
                data-next-status="${nextStatus}"
                data-roll-no="${escapeHtml(r.roll_no)}"
                data-record-date="${escapeHtml(r.date)}"
                class="relative inline-flex h-6 w-11 shrink-0 cursor-pointer items-center rounded-full transition-colors ${toggleBg}"
              >
                <span class="inline-block h-5 w-5 transform rounded-full bg-white shadow transition-transform ${knobPos}"></span>
              </button>
            </td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-toggle-record]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const recordId = btn.getAttribute("data-toggle-record") || "";
        const studentId = btn.getAttribute("data-student-id") || "";
        const nextStatus = btn.getAttribute("data-next-status");
        const rollNo = btn.getAttribute("data-roll-no") || "";
        const recDate = btn.getAttribute("data-record-date") || selectedDate;
        btn.disabled = true;
        try {
          const res = recordId
            ? await apiFetch(`/api/attendance/${recordId}`, {
                method: "PATCH",
                body: JSON.stringify({ status: nextStatus, roll_no: rollNo, date: recDate }),
              })
            : await apiFetch("/api/attendance/override", {
                method: "PUT",
                body: JSON.stringify({
                  student_id: studentId ? Number(studentId) : undefined,
                  roll_no: rollNo,
                  date: recDate,
                  status: nextStatus,
                }),
              });
          showToast(`Updated ${res.record.name} (${res.record.date}) → ${res.record.status}`);
          if (res.record) {
            upsertLocalAttendanceRecords([res.record], false);
            window.frsCloud?.saveAttendanceToCloud?.(res.record);
          }
          if (res.attendance) saveAttendanceToBundle(res.attendance);
          loadReviewAttendance();
        } catch (err) {
          showToast(err.message, "error");
        } finally {
          btn.disabled = false;
        }
      });
    });
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="8" class="px-4 py-6 text-center text-xs text-rose-300">${escapeHtml(err.message)}</td></tr>`;
  }
}

document.getElementById("review-date")?.addEventListener("change", loadReviewAttendance);

let reviewSearchTimer = null;
document.getElementById("review-search")?.addEventListener("input", () => {
  clearTimeout(reviewSearchTimer);
  reviewSearchTimer = setTimeout(loadReviewAttendance, 260);
});

["review-date", "review-search"].forEach((id) => {
  document.getElementById(id)?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      clearTimeout(reviewSearchTimer);
      loadReviewAttendance();
    }
  });
});

document.getElementById("review-filter-btn")?.addEventListener("click", () => {
  clearTimeout(reviewSearchTimer);
  loadReviewAttendance();
});
document.getElementById("review-clear-btn")?.addEventListener("click", () => {
  clearTimeout(reviewSearchTimer);
  const dateInput = document.getElementById("review-date");
  if (dateInput) dateInput.value = getLocalDateStr();
  document.getElementById("review-search").value = "";
  loadReviewAttendance();
});

document.getElementById("review-override-form")?.addEventListener("submit", async (event) => {
  event.preventDefault();
  const overrideSelectEl = document.getElementById("override-student-select");
  const studentId = overrideSelectEl?.value || "";
  const rollNo = overrideSelectEl?.selectedOptions?.[0]?.dataset?.roll || "";
  const targetDate = document.getElementById("override-date").value;
  const status = document.getElementById("override-status").value;

  if (!studentId || !targetDate) {
    showToast("Select a student and date for manual override.", "error");
    return;
  }

  try {
    const res = await apiFetch("/api/attendance/override", {
      method: "PUT",
      body: JSON.stringify({
        student_id: Number(studentId),
        roll_no: rollNo,
        date: targetDate,
        status,
      }),
    });
    showToast(`Saved override: ${res.record.name} (${res.record.date}) → ${res.record.status}`);
    if (res.record) {
      upsertLocalAttendanceRecords([res.record], false);
      window.frsCloud?.saveAttendanceToCloud?.(res.record);
    }
    if (res.attendance) saveAttendanceToBundle(res.attendance);
    loadReviewAttendance();
  } catch (err) {
    showToast(err.message, "error");
  }
});

function csvCell(value) {
  let text = value == null ? "" : String(value);
  if (text && ["=", "+", "-", "@"].includes(text[0])) {
    text = `'${text}`;
  }
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

document.getElementById("print-report-btn")?.addEventListener("click", () => {
  const records = Array.isArray(lastReviewRecords) ? lastReviewRecords : [];
  const selectedDate = getSelectedReviewDate();
  const searchVal = (document.getElementById("review-search")?.value || "").trim();

  let dateText = selectedDate;
  if (searchVal) {
    dateText += ` · Filter: "${searchVal}"`;
  }

  const enrolledNum = Number(document.getElementById("rev-kpi-total")?.textContent || 0);
  const presentCount = records.filter((r) => String(r.status || "").toLowerCase() === "present").length;
  const absentCount = Math.max(0, enrolledNum - presentCount);
  const pct = enrolledNum > 0 ? Math.min(100, (presentCount / enrolledNum) * 100) : 0;

  const rangeEl = document.getElementById("print-date-range");
  const genEl = document.getElementById("print-generated-at");
  const enrolledEl = document.getElementById("print-kpi-enrolled");
  const presentEl = document.getElementById("print-kpi-present");
  const absentEl = document.getElementById("print-kpi-absent");
  const pctEl = document.getElementById("print-kpi-pct");

  if (rangeEl) rangeEl.textContent = dateText;
  if (genEl) genEl.textContent = `${getLocalDateStr()} ${getLocalTimeStr()} IST`;
  if (enrolledEl) enrolledEl.textContent = String(enrolledNum);
  if (presentEl) presentEl.textContent = String(presentCount);
  if (absentEl) absentEl.textContent = String(absentCount);
  if (pctEl) pctEl.textContent = `${pct.toFixed(1)}%`;

  window.print();
});

document.getElementById("clear-attendance-btn")?.addEventListener("click", async (event) => {
  const btn = event.currentTarget;
  if (
    !window.confirm(
      "Clear ALL attendance records from Firestore, SQLite, and local storage? Enrolled students and face samples will remain untouched."
    )
  ) {
    return;
  }

  btn.disabled = true;
  try {
    if (window.frsCloud?.clearAllAttendanceFromCloud) {
      await window.frsCloud.clearAllAttendanceFromCloud();
    }
    await apiFetch("/api/attendance/clear", { method: "DELETE" });

    saveLocalAttendanceRecords([]);
    saveAttendanceToBundle([]);
    seenAlreadyMarked.clear();
    lastAutoMarkedRoll = null;
    autoMarkCooldownUntil = 0;
    multiFaceTracks = [];
    markInFlight = false;
    try {
      sessionStorage.removeItem(ATTENDANCE_STORAGE_KEY);
    } catch (_) {}

    const students = loadSyncBundle()?.students || [];
    const resetSummary = computeLocalReviewSummary([], students, getSelectedReviewDate());
    renderReviewSummary(resetSummary);
    renderTodayAttendanceList([]);
    await loadReviewAttendance();

    showToast("All attendance records cleared.");
  } catch (err) {
    showToast(err.message || "Could not clear attendance records.", "error");
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("export-csv-btn")?.addEventListener("click", () => {
  const records = Array.isArray(lastReviewRecords) ? lastReviewRecords : [];
  if (records.length === 0) {
    showToast("No attendance records to export for the selected date.", "error");
    return;
  }

  const header = ["Date", "Time", "Roll No", "Student", "Section", "Confidence", "Status"];
  const rows = records.map((r) => {
    const conf = r.confidence != null ? `${Number(r.confidence).toFixed(1)}%` : "Manual";
    return [
      r.date || "",
      r.time || "",
      r.roll_no || "",
      r.name || "",
      r.section || "",
      conf,
      r.status || "",
    ].map(csvCell).join(",");
  });

  const csvContent = [header.join(","), ...rows].join("\r\n");
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);

  const suffix = getSelectedReviewDate();

  const link = document.createElement("a");
  link.href = url;
  link.download = `frs-attendance-report-${suffix}.csv`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  showToast(`Exported ${records.length} attendance record${records.length === 1 ? "" : "s"} to CSV.`);
});

// ---------------------------------------------------------------------------
// Math Lab (Eigenfaces): Matrix View, Linear Transforms & Eigenvalues Chart
// ---------------------------------------------------------------------------

function ensureMatrixGridCells() {
  const gridEl = document.getElementById("lab-matrix-grid");
  const inspector = document.getElementById("lab-cell-inspector");
  if (!gridEl) return;
  if (labGridCells.length === 100) return;

  gridEl.innerHTML = "";
  labGridCells = [];
  for (let r = 0; r < 10; r += 1) {
    for (let c = 0; c < 10; c += 1) {
      const cell = document.createElement("div");
      cell.className =
        "flex aspect-square items-center justify-center rounded-md border border-slate-800/60 font-medium transition-transform hover:scale-110 hover:ring-2 hover:ring-indigo-400";
      cell.dataset.row = String(r);
      cell.dataset.col = String(c);
      cell.addEventListener("mouseenter", () => {
        if (inspector) {
          inspector.textContent = `M[${r}, ${c}] = ${cell.textContent}`;
        }
      });
      gridEl.appendChild(cell);
      labGridCells.push(cell);
    }
  }
}

function drawGrayscaleMatrixOnCanvas(canvasId, matrix100) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !matrix100) return;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(100, 100);
  const data = imgData.data;

  for (let y = 0; y < 100; y += 1) {
    const row = matrix100[y];
    for (let x = 0; x < 100; x += 1) {
      const v = Math.max(0, Math.min(255, Math.round(row[x])));
      const idx = (y * 100 + x) * 4;
      data[idx] = v;
      data[idx + 1] = v;
      data[idx + 2] = v;
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

function updateMatrixGrid10x10(grid10) {
  ensureMatrixGridCells();
  if (!labGridCells.length) return;
  let k = 0;
  for (let r = 0; r < 10; r += 1) {
    for (let c = 0; c < 10; c += 1) {
      const v = Math.max(0, Math.min(255, Math.round(grid10[r][c])));
      const cell = labGridCells[k++];
      cell.textContent = String(v);
      cell.style.backgroundColor = `rgb(${v}, ${v}, ${v})`;
      cell.style.color = v > 135 ? "#0f172a" : "#f8fafc";
    }
  }
}

function applyLinearTransformations() {
  if (!labSourceMatrix) return;

  const angleDeg = Number(document.getElementById("slider-rotate")?.value || 0);
  const scale = Number(document.getElementById("slider-scale")?.value || 1);
  const contrast = Number(document.getElementById("slider-contrast")?.value || 1);
  const brightness = Number(document.getElementById("slider-brightness")?.value || 0);

  document.getElementById("val-rotate").textContent = `${angleDeg}°`;
  document.getElementById("val-scale").textContent = `${scale.toFixed(2)}×`;
  document.getElementById("val-contrast").textContent = `${contrast.toFixed(2)}×`;
  document.getElementById("val-brightness").textContent = `${brightness >= 0 ? "+" : ""}${brightness}`;

  const rad = (angleDeg * Math.PI) / 180;
  const cosT = Math.cos(rad);
  const sinT = Math.sin(rad);
  const cx = 49.5;
  const cy = 49.5;

  // Update 3x3 Homogeneous Affine Matrix display (rotation + scaling around center)
  const a = scale * cosT;
  const b = -scale * sinT;
  const c = scale * sinT;
  const d = scale * cosT;
  const tx = cx - a * cx - b * cy;
  const ty = cy - c * cx - d * cy;

  const affineEl = document.getElementById("lab-affine-matrix");
  if (affineEl) {
    affineEl.innerHTML = `
      <span>${a.toFixed(2)}</span><span>${b.toFixed(2)}</span><span>${tx.toFixed(1)}</span>
      <span>${c.toFixed(2)}</span><span>${d.toFixed(2)}</span><span>${ty.toFixed(1)}</span>
      <span class="text-slate-500">0</span><span class="text-slate-500">0</span><span class="text-slate-500">1</span>`;
  }
  const eqEl = document.getElementById("lab-intensity-eq");
  if (eqEl) {
    const sign = brightness >= 0 ? "+" : "−";
    eqEl.textContent = `M′ = clip(${contrast.toFixed(2)}·(M−128) + 128 ${sign} ${Math.abs(brightness)}, 0, 255)`;
  }

  // Inverse-map each output pixel (x', y') back to source (srcX, srcY) with bilinear interpolation
  const canvas = document.getElementById("lab-transformed-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const imgData = ctx.createImageData(100, 100);
  const outPixels = imgData.data;

  const blockSums = Array.from({ length: 10 }, () => new Array(10).fill(0));
  let sum = 0;
  let sumSq = 0;

  for (let y = 0; y < 100; y += 1) {
    const dy = (y - cy) / scale;
    const br = Math.floor(y / 10);
    for (let x = 0; x < 100; x += 1) {
      const dx = (x - cx) / scale;
      const srcX = cx + dx * cosT + dy * sinT;
      const srcY = cy - dx * sinT + dy * cosT;

      let sampled = 0;
      if (srcX >= 0 && srcX <= 99 && srcY >= 0 && srcY <= 99) {
        const x0 = Math.floor(srcX);
        const y0 = Math.floor(srcY);
        const x1 = Math.min(99, x0 + 1);
        const y1 = Math.min(99, y0 + 1);
        const fx = srcX - x0;
        const fy = srcY - y0;

        const v00 = labSourceMatrix[y0][x0];
        const v10 = labSourceMatrix[y0][x1];
        const v01 = labSourceMatrix[y1][x0];
        const v11 = labSourceMatrix[y1][x1];
        sampled =
          v00 * (1 - fx) * (1 - fy) +
          v10 * fx * (1 - fy) +
          v01 * (1 - fx) * fy +
          v11 * fx * fy;
      }

      const vPrime = Math.max(
        0,
        Math.min(255, Math.round(contrast * (sampled - 128) + 128 + brightness))
      );
      const idx = (y * 100 + x) * 4;
      outPixels[idx] = vPrime;
      outPixels[idx + 1] = vPrime;
      outPixels[idx + 2] = vPrime;
      outPixels[idx + 3] = 255;

      blockSums[br][Math.floor(x / 10)] += vPrime;
      sum += vPrime;
      sumSq += vPrime * vPrime;
    }
  }

  ctx.putImageData(imgData, 0, 0);

  const grid10 = blockSums.map((row) => row.map((s) => Math.round(s / 100)));
  updateMatrixGrid10x10(grid10);

  const n = 10000;
  const mean = sum / n;
  const variance = Math.max(0, sumSq / n - mean * mean);
  const std = Math.sqrt(variance);
  const frob = Math.sqrt(sumSq);

  const statsEl = document.getElementById("lab-matrix-stats");
  if (statsEl) {
    statsEl.textContent = `μ = ${mean.toFixed(1)} · σ = ${std.toFixed(1)} · ‖M′‖F = ${frob.toFixed(0)}`;
  }
}

async function loadMatrixFromLocalCache(rollNo) {
  const bundle = loadSyncBundle();
  const upper = String(rollNo || "").trim().toUpperCase();
  const samples = bundle?.dataset?.[upper];
  if (!Array.isArray(samples) || samples.length === 0) return null;

  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const off = document.createElement("canvas");
      off.width = 100;
      off.height = 100;
      const ctx = off.getContext("2d");
      ctx.drawImage(img, 0, 0, 100, 100);
      const { data } = ctx.getImageData(0, 0, 100, 100);
      const mat = [];
      for (let y = 0; y < 100; y += 1) {
        const row = [];
        for (let x = 0; x < 100; x += 1) {
          const i = (y * 100 + x) * 4;
          const lum = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
          row.push(lum);
        }
        mat.push(row);
      }
      resolve(mat);
    };
    img.onerror = () => resolve(null);
    img.src = samples[0];
  });
}

async function loadStudentMatrix(rollNo) {
  const emptyEl = document.getElementById("lab-matrix-empty");
  const contentEl = document.getElementById("lab-matrix-content");
  if (!rollNo) {
    labSourceMatrix = null;
    emptyEl?.classList.remove("hidden");
    contentEl?.classList.add("hidden");
    return;
  }

  try {
    await window.syncModelToBackendIfNeeded?.();
    let data = null;
    try {
      data = await apiFetch(`/api/math/student-matrix/${encodeURIComponent(rollNo)}`);
    } catch (_) {
      data = null;
    }

    let matrix = data?.pixels_100x100 || data?.matrix_100x100 || null;
    if (!matrix) {
      matrix = await loadMatrixFromLocalCache(rollNo);
    }
    if (!matrix) {
      throw new Error(`No face samples found for ${rollNo}.`);
    }

    labSourceMatrix = matrix;
    emptyEl?.classList.add("hidden");
    contentEl?.classList.remove("hidden");

    drawGrayscaleMatrixOnCanvas("lab-original-canvas", labSourceMatrix);
    applyLinearTransformations();
  } catch (err) {
    labSourceMatrix = null;
    emptyEl?.classList.remove("hidden");
    contentEl?.classList.add("hidden");
    showToast(err.message, "error");
  }
}

function autoSelectFirstLabStudent() {
  const labSelect = document.getElementById("lab-student-select");
  if (!labSelect) return;
  if (labSelect.value) {
    loadStudentMatrix(labSelect.value);
    return;
  }
  const options = Array.from(labSelect.options).filter((o) => o.value);
  const withSamples = options.find((o) => Number(o.dataset.samples || 0) > 0) || options[0];
  if (withSamples) {
    labSelect.value = withSamples.value;
    loadStudentMatrix(withSamples.value);
  } else {
    loadStudentMatrix("");
  }
}

document.getElementById("lab-student-select")?.addEventListener("change", (event) => {
  loadStudentMatrix(event.target.value);
});

["slider-rotate", "slider-scale", "slider-contrast", "slider-brightness"].forEach((id) => {
  document.getElementById(id)?.addEventListener("input", applyLinearTransformations);
});

document.getElementById("lab-reset-sliders-btn")?.addEventListener("click", () => {
  document.getElementById("slider-rotate").value = "0";
  document.getElementById("slider-scale").value = "1";
  document.getElementById("slider-contrast").value = "1";
  document.getElementById("slider-brightness").value = "0";
  applyLinearTransformations();
});

function renderEigenvaluesSvgChart(chartData) {
  const container = document.getElementById("lab-eigenvalues-chart");
  if (!container) return;
  if (!chartData || chartData.length === 0) {
    container.innerHTML = `<p class="py-6 text-center text-xs text-slate-500">No eigenvalue data available.</p>`;
    return;
  }

  const width = Math.max(540, chartData.length * 64 + 80);
  const height = 240;
  const padLeft = 48;
  const padRight = 24;
  const padTop = 28;
  const padBottom = 42;
  const innerW = width - padLeft - padRight;
  const innerH = height - padTop - padBottom;

  const maxPct = Math.max(10, Math.ceil(Math.max(...chartData.map((d) => d.variance_pct)) / 10) * 10);
  const slotW = innerW / chartData.length;
  const barW = Math.min(44, slotW * 0.62);

  // Horizontal grid lines
  const gridTicks = [0, 0.25, 0.5, 0.75, 1];
  const gridLines = gridTicks
    .map((frac) => {
      const y = padTop + innerH * (1 - frac);
      const label = `${Math.round(maxPct * frac)}%`;
      return `
        <line x1="${padLeft}" y1="${y}" x2="${width - padRight}" y2="${y}" stroke="#1e293b" stroke-dasharray="4 4" />
        <text x="${padLeft - 8}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10" font-family="JetBrains Mono, monospace">${label}</text>`;
    })
    .join("");

  const bars = chartData
    .map((item, i) => {
      const barH = Math.max(2, (item.variance_pct / maxPct) * innerH);
      const x = padLeft + i * slotW + (slotW - barW) / 2;
      const y = padTop + innerH - barH;
      const cx = x + barW / 2;
      const cumPct = Number(item.cumulative_pct ?? item.variance_pct ?? 0);
      return `
        <g>
          <title>${escapeHtml(item.component)}: λ=${item.eigenvalue}, ${item.variance_pct}% variance (cumulative ${cumPct}%)</title>
          <rect x="${x}" y="${y}" width="${barW}" height="${barH}" rx="6" fill="url(#eigenBarGrad)" />
          <text x="${cx}" y="${Math.max(14, y - 6)}" text-anchor="middle" fill="#a5b4fc" font-size="10" font-weight="600" font-family="JetBrains Mono, monospace">${Number(item.variance_pct || 0).toFixed(1)}%</text>
          <text x="${cx}" y="${height - 20}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600" font-family="JetBrains Mono, monospace">${escapeHtml(item.component)}</text>
          <text x="${cx}" y="${height - 6}" text-anchor="middle" fill="#64748b" font-size="9" font-family="JetBrains Mono, monospace">Σ ${cumPct.toFixed(0)}%</text>
        </g>`;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" class="h-auto w-full min-w-[520px]" role="img" aria-label="Eigenvalues explained variance bar chart">
      <defs>
        <linearGradient id="eigenBarGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#38bdf8" />
          <stop offset="55%" stop-color="#6366f1" />
          <stop offset="100%" stop-color="#312e81" />
        </linearGradient>
      </defs>
      ${gridLines}
      <line x1="${padLeft}" y1="${padTop + innerH}" x2="${width - padRight}" y2="${padTop + innerH}" stroke="#334155" />
      ${bars}
    </svg>`;
}

async function loadEigenfacesShowcase() {
  const emptyEl = document.getElementById("lab-eigen-empty");
  const contentEl = document.getElementById("lab-eigen-content");
  const galleryEl = document.getElementById("lab-eigenfaces-gallery");
  const meanImg = document.getElementById("lab-mean-face-img");
  const totalVarBadge = document.getElementById("lab-total-variance-badge");

  try {
    await window.syncModelToBackendIfNeeded?.();
    let viz = await apiFetch("/api/math-lab/pca");
    if (!viz.trained) {
      const synced = await window.syncModelToBackendIfNeeded?.();
      if (synced) {
        viz = await apiFetch("/api/math-lab/pca");
      }
    }
    if (!viz.trained || !(viz.eigenfaces || []).length) {
      if (emptyEl) {
        emptyEl.textContent = "Enroll at least 2 students to view eigenfaces.";
        emptyEl.classList.remove("hidden");
      }
      contentEl?.classList.add("hidden");
      return;
    }

    emptyEl?.classList.add("hidden");
    contentEl?.classList.remove("hidden");

    const meanSrc = viz.mean_face || viz.mean_face_b64;
    if (meanImg && meanSrc) {
      meanImg.src = meanSrc;
    }
    if (totalVarBadge) {
      totalVarBadge.textContent = `Total: ${Number(viz.total_explained_pct || 0).toFixed(2)}% variance (${viz.n_components} PCs)`;
    }

    if (galleryEl) {
      galleryEl.innerHTML = (viz.eigenfaces || [])
        .map(
          (ef, idx) => `
          <div class="rounded-xl border border-slate-800 bg-slate-950/75 p-3 text-center">
            <img
              src="${ef.image_b64}"
              alt="${escapeHtml(ef.label || `Eigenface ${idx + 1}`)}"
              class="pixelated mx-auto aspect-square w-full rounded-lg border border-slate-700 bg-black object-cover"
            />
            <p class="mt-2 text-xs font-bold text-indigo-300">${escapeHtml(ef.component || ef.label || `Eigenface ${idx + 1}`)}</p>
            <p class="font-mono-math text-[10px] text-slate-300">${Number(ef.variance_pct || 0).toFixed(1)}% var</p>
            <p class="font-mono-math text-[9px] text-slate-500">λ=${Number(ef.eigenvalue || 0).toExponential(1)}</p>
          </div>`
        )
        .join("");
    }

    renderEigenvaluesSvgChart(viz.eigenvalues || viz.eigenvalues_chart || []);
  } catch (err) {
    emptyEl?.classList.remove("hidden");
    contentEl?.classList.add("hidden");
    showToast(err.message, "error");
  }
}

// ---------------------------------------------------------------------------
// Live Eigenface Reconstruction (Math Lab)
// ---------------------------------------------------------------------------

const reconCache = new Map();
let reconInFlight = false;
let pendingReconRequest = null;

function applyReconResultToUI(data, requestedK) {
  const emptyEl = document.getElementById("lab-recon-empty");
  const contentEl = document.getElementById("lab-recon-content");
  const origImg = document.getElementById("recon-original-img");
  const reconImg = document.getElementById("recon-reconstructed-img");
  const errorEl = document.getElementById("recon-error-value");
  const varEl = document.getElementById("recon-variance-value");
  const kValueEl = document.getElementById("recon-k-value");
  const kHeadingEl = document.getElementById("recon-k-heading");
  const noteEl = document.getElementById("recon-components-note");
  const statusPill = document.getElementById("recon-status-pill");

  if (!data || !data.trained) {
    emptyEl?.classList.remove("hidden");
    contentEl?.classList.add("hidden");
    return;
  }

  emptyEl?.classList.add("hidden");
  contentEl?.classList.remove("hidden");

  if (origImg && data.original_b64) {
    origImg.src = data.original_b64;
  }
  if (reconImg && data.reconstructed_b64) {
    reconImg.src = data.reconstructed_b64;
  }

  const usedK = Number(data.k || requestedK || 1);
  const maxK = Number(data.n_components || usedK);
  if (kValueEl) {
    kValueEl.textContent =
      usedK !== Number(requestedK) ? `k = ${usedK} (max ${maxK})` : `k = ${usedK}`;
  }
  if (kHeadingEl) {
    kHeadingEl.textContent = `Reconstructed Face (x̂, k = ${usedK})`;
  }
  if (errorEl) {
    errorEl.textContent = Number(data.reconstruction_error ?? 0).toFixed(2);
  }
  if (varEl) {
    varEl.textContent = `${Number(data.cumulative_variance_pct ?? 0).toFixed(2)}%`;
  }
  if (noteEl) {
    noteEl.textContent = `Captured by top ${usedK} of ${maxK} eigenvectors`;
  }
  if (statusPill) {
    statusPill.textContent = "Live PCA";
  }
}

async function requestEigenfaceReconstruction(rollNo, k) {
  const emptyEl = document.getElementById("lab-recon-empty");
  const contentEl = document.getElementById("lab-recon-content");
  const kValueEl = document.getElementById("recon-k-value");
  const kHeadingEl = document.getElementById("recon-k-heading");
  const statusPill = document.getElementById("recon-status-pill");

  if (!rollNo) {
    emptyEl?.classList.remove("hidden");
    contentEl?.classList.add("hidden");
    return;
  }

  const kInt = Math.max(1, Math.min(15, Number(k) || 1));
  if (kValueEl) kValueEl.textContent = `k = ${kInt}`;
  if (kHeadingEl) kHeadingEl.textContent = `Reconstructed Face (x̂, k = ${kInt})`;

  const cacheKey = `${rollNo}:${kInt}`;
  if (reconCache.has(cacheKey)) {
    applyReconResultToUI(reconCache.get(cacheKey), kInt);
    return;
  }

  if (reconInFlight) {
    pendingReconRequest = { rollNo, k: kInt };
    if (statusPill) statusPill.textContent = "Updating…";
    return;
  }

  reconInFlight = true;
  if (statusPill) statusPill.textContent = "Computing…";

  try {
    await window.syncModelToBackendIfNeeded?.();
    let res = await apiFetch(
      `/api/math-lab/reconstruct?roll_number=${encodeURIComponent(rollNo)}&k=${kInt}`
    );
    if (!res.trained) {
      const synced = await window.syncModelToBackendIfNeeded?.();
      if (synced) {
        res = await apiFetch(
          `/api/math-lab/reconstruct?roll_number=${encodeURIComponent(rollNo)}&k=${kInt}`
        );
      }
    }

    if (res.trained) {
      reconCache.set(cacheKey, res);
    }
    applyReconResultToUI(res, kInt);
  } catch (err) {
    if (statusPill) statusPill.textContent = "Error";
    showToast(err.message, "error");
  } finally {
    reconInFlight = false;
    if (pendingReconRequest) {
      const next = pendingReconRequest;
      pendingReconRequest = null;
      requestEigenfaceReconstruction(next.rollNo, next.k);
    }
  }
}

function autoSelectFirstReconStudent() {
  const reconSelect = document.getElementById("recon-student-select");
  const kSlider = document.getElementById("recon-k-slider");
  if (!reconSelect) return;

  const kVal = Number(kSlider?.value || 5);
  if (reconSelect.value) {
    requestEigenfaceReconstruction(reconSelect.value, kVal);
    return;
  }

  const options = Array.from(reconSelect.options).filter((o) => o.value);
  const withSamples = options.find((o) => Number(o.dataset.samples || 0) > 0) || options[0];
  if (withSamples) {
    reconSelect.value = withSamples.value;
    requestEigenfaceReconstruction(withSamples.value, kVal);
  } else {
    requestEigenfaceReconstruction("", kVal);
  }
}

document.getElementById("recon-student-select")?.addEventListener("change", (event) => {
  const kVal = Number(document.getElementById("recon-k-slider")?.value || 5);
  requestEigenfaceReconstruction(event.target.value, kVal);
});

document.getElementById("recon-k-slider")?.addEventListener("input", (event) => {
  const rollNo = document.getElementById("recon-student-select")?.value || "";
  if (rollNo) {
    requestEigenfaceReconstruction(rollNo, Number(event.target.value));
  }
});

async function loadMathLab() {
  try {
    await window.syncModelToBackendIfNeeded?.();
    const data = await apiFetch("/api/math/status");
    const model = data.model || {};
    const meta = (data.database && data.database.latest_model) || null;

    document.getElementById("lab-img-size").textContent = model.image_size || "100x100";
    document.getElementById("lab-components").textContent = meta
      ? meta.n_components
      : model.n_components ?? 20;
    document.getElementById("lab-dataset").textContent = model.dataset_images ?? 0;
    document.getElementById("lab-model-state").textContent = model.trained ? "Trained" : "Untrained";
    document.getElementById("lab-threshold").textContent = `Threshold: ${model.threshold ?? 3600.0}`;

    const lastTrainedEl = document.getElementById("lab-last-trained");
    if (lastTrainedEl) {
      lastTrainedEl.textContent = meta
        ? `Last trained: ${meta.trained_at} · ${meta.n_samples} samples · ${(Number(meta.explained_variance || 0) * 100).toFixed(2)}% variance`
        : "Auto-retrains after every student enrollment.";
    }

    const libs = model.libraries || {};
    const container = document.getElementById("lab-libraries");
    const items = [
      { key: "pillow", label: "Pillow (PIL)", role: "Grayscale conversion & LANCZOS resizing" },
      { key: "numpy", label: "NumPy", role: "Covariance matrix, eigh() & norms" },
      { key: "scikit_learn", label: "Scikit-Learn", role: "Math stack validation & utilities" },
    ];
    container.innerHTML = items
      .map(({ key, label, role }) => {
        const info = libs[key];
        const ok = Boolean(info && info.installed);
        const badgeClass = ok
          ? "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30"
          : "bg-amber-500/15 text-amber-300 ring-amber-500/30";
        const badgeText = ok ? `v${info.version || "ready"}` : "Not installed";
        return `
          <div class="flex items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-950/70 px-4 py-3">
            <div>
              <p class="text-sm font-medium text-white">${label}</p>
              <p class="text-xs text-slate-400">${role}</p>
            </div>
            <span class="shrink-0 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ${badgeClass}">${escapeHtml(badgeText)}</span>
          </div>`;
      })
      .join("");
  } catch (err) {
    showToast(err.message, "error");
  }

  loadEigenfacesShowcase();
  autoSelectFirstReconStudent();
}

document.getElementById("retrain-pca-btn")?.addEventListener("click", async (event) => {
  const btn = event.currentTarget;
  const spinner = document.getElementById("retrain-pca-spinner");
  const label = document.getElementById("retrain-pca-label");
  btn.disabled = true;
  spinner?.classList.remove("hidden");
  if (label) label.textContent = "Retraining…";
  try {
    await window.syncModelToBackendIfNeeded?.();
    const res = await apiFetch("/api/retrain", { method: "POST" });
    const m = res.model || {};
    if (res.sync_bundle) {
      saveSyncBundle(res.sync_bundle);
    }
    reconCache.clear();
    if (m.trained) {
      showToast(`PCA retrained (${m.n_components} components, ${m.explained_variance}% variance).`);
    } else {
      showToast(m.reason || "Not enough samples to train PCA.", "error");
    }
    await loadMathLab();
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    spinner?.classList.add("hidden");
    if (label) label.textContent = "Retrain PCA";
  }
});

// ---------------------------------------------------------------------------
// Backup & Restore Dataset (localStorage Export / Import)
// ---------------------------------------------------------------------------

const PENDING_TOAST_KEY = "frs_pending_toast";

function exportDatasetBackup() {
  const bundle = loadSyncBundle() || {};
  const students = Array.isArray(bundle.students) ? bundle.students : [];
  const dataset =
    bundle.dataset && typeof bundle.dataset === "object" && !Array.isArray(bundle.dataset)
      ? bundle.dataset
      : {};
  const embeddings = loadLocalEmbeddingsMap();
  const attendance = loadLocalAttendanceRecords();

  const payload = {
    version: 2,
    exported_at: new Date().toISOString(),
    students,
    dataset,
    descriptors: embeddings,
    embeddings,
    attendance,
    model_b64: bundle.model_b64 || null,
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `frs-backup-${getLocalDateStr()}.json`;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);

  showToast(
    `Backup exported (${students.length} student${students.length === 1 ? "" : "s"}, ${attendance.length} attendance record${attendance.length === 1 ? "" : "s"}).`
  );
}

function validateBackupPayload(parsed) {
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return "Backup file must be a valid JSON object.";
  }
  if (!Array.isArray(parsed.students)) {
    return "Invalid backup: missing 'students' array.";
  }
  if (!parsed.dataset || typeof parsed.dataset !== "object" || Array.isArray(parsed.dataset)) {
    return "Invalid backup: missing 'dataset' face samples map.";
  }
  if (!Array.isArray(parsed.attendance)) {
    return "Invalid backup: missing 'attendance' array.";
  }
  for (const [roll, samples] of Object.entries(parsed.dataset)) {
    if (!roll || !Array.isArray(samples)) {
      return `Invalid backup: face samples for '${roll}' must be an array.`;
    }
  }
  return null;
}

async function importDatasetBackup(file) {
  if (!file) return;
  const importBtn = document.getElementById("import-backup-btn");
  if (importBtn) importBtn.disabled = true;

  try {
    const rawText = await file.text();
    let parsed;
    try {
      parsed = JSON.parse(rawText);
    } catch (_) {
      throw new Error("Could not parse JSON. Please select a valid .json backup file.");
    }

    const validationError = validateBackupPayload(parsed);
    if (validationError) {
      throw new Error(validationError);
    }

    const rawEmbeddings = parsed.descriptors || parsed.embeddings || {};
    const embeddings =
      rawEmbeddings && typeof rawEmbeddings === "object" && !Array.isArray(rawEmbeddings)
        ? rawEmbeddings
        : {};

    saveLocalAttendanceRecords(parsed.attendance);
    saveSyncBundle({
      students: parsed.students,
      dataset: parsed.dataset,
      embeddings,
      attendance: parsed.attendance,
      model_b64: null,
    });

    await window.syncModelToBackendIfNeeded?.();

    // Sync restored 128-D embeddings to Firestore if signed in
    if (window.frsCloud?.saveStudentEmbeddingsToCloud) {
      await Promise.all(
        Object.entries(embeddings).map(([roll, descriptors]) => {
          const st = parsed.students.find(
            (item) => String(item.roll_no || "").toUpperCase() === String(roll).toUpperCase()
          );
          return window.frsCloud.saveStudentEmbeddingsToCloud({
            roll_no: roll,
            name: st?.name || "",
            section: st?.section || "",
            descriptors,
          });
        })
      );
    }

    const msg = `Backup restored (${parsed.students.length} student${parsed.students.length === 1 ? "" : "s"}, ${parsed.attendance.length} attendance record${parsed.attendance.length === 1 ? "" : "s"}) and PCA model retrained.`;
    try {
      sessionStorage.setItem(PENDING_TOAST_KEY, JSON.stringify({ message: msg, type: "success" }));
    } catch (_) {}

    window.location.reload();
  } catch (err) {
    showToast(err.message || "Failed to import backup.", "error");
  } finally {
    if (importBtn) importBtn.disabled = false;
  }
}

document.getElementById("export-backup-btn")?.addEventListener("click", exportDatasetBackup);

document.getElementById("import-backup-btn")?.addEventListener("click", () => {
  const input = document.getElementById("backup-import-input");
  if (input) {
    input.value = "";
    input.click();
  }
});

document.getElementById("backup-import-input")?.addEventListener("change", (event) => {
  const file = event.target?.files?.[0];
  if (file) {
    importDatasetBackup(file);
  }
});

// ---------------------------------------------------------------------------
// Initialize
// ---------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  closeSidebar();
  initFirebaseRouteProtection();
  initFilmstrip();
  renderVoiceToggle();
  loadTeacherProfile();
  const initialTab = window.location.hash.replace("#", "") || "enroll";
  activateTab(initialTab);

  try {
    const pendingRaw = sessionStorage.getItem(PENDING_TOAST_KEY);
    if (pendingRaw) {
      sessionStorage.removeItem(PENDING_TOAST_KEY);
      const pending = JSON.parse(pendingRaw);
      if (pending?.message) {
        showToast(pending.message, pending.type || "success");
      }
    }
  } catch (_) {}
});
