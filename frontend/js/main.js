/**
 * FRS — Eigenface Attendance System
 * Hydrates the landing page with live server, SQLite, and math-stack status.
 */

const setText = (id, value) => {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
};

const renderBadge = (el, ok, okText, warnText) => {
  if (!el) return;
  el.textContent = ok ? okText : warnText;
  el.className = ok
    ? "inline-flex items-center gap-1.5 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300 ring-1 ring-emerald-500/30"
    : "inline-flex items-center gap-1.5 rounded-full bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-300 ring-1 ring-amber-500/30";
};

const renderServerPill = (online) => {
  const pill = document.getElementById("server-status-pill");
  const dot = document.getElementById("server-status-dot");
  const label = document.getElementById("server-status-label");
  if (!pill || !dot || !label) return;

  if (online) {
    pill.className =
      "inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300";
    dot.className = "h-2 w-2 rounded-full bg-emerald-400";
    label.textContent = "System Online";
  } else {
    pill.className =
      "inline-flex items-center gap-2 rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-300";
    dot.className = "h-2 w-2 rounded-full bg-amber-400";
    label.textContent = "Preview Mode (Offline)";
  }
};

const renderLibraries = (libraries = {}) => {
  const container = document.getElementById("library-status-list");
  if (!container) return;

  const entries = [
    { key: "opencv", label: "OpenCV (cv2)" },
    { key: "numpy", label: "NumPy" },
    { key: "scikit_learn", label: "Scikit-Learn (PCA)" },
  ];

  container.innerHTML = entries
    .map(({ key, label }) => {
      const info = libraries[key];
      const installed = Boolean(info && info.installed);
      const badgeClass = installed
        ? "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30"
        : "bg-slate-700/60 text-slate-300 ring-slate-600/60";
      const badgeText = installed
        ? info.version
          ? `v${info.version}`
          : "Ready"
        : "Not installed";

      return `
        <div class="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-3">
          <span class="text-sm font-medium text-slate-200">${label}</span>
          <span class="rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ${badgeClass}">${badgeText}</span>
        </div>
      `;
    })
    .join("");
};

async function loadSystemStatus() {
  try {
    const response = await fetch("/api/status", {
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const data = await response.json();
    const db = data.database || {};
    const model = data.model || {};

    renderServerPill(true);
    if (data.authenticated) {
      const navAuth = document.getElementById("nav-auth-btn");
      const heroAuth = document.getElementById("hero-auth-btn");
      if (navAuth) {
        navAuth.href = "/dashboard";
        navAuth.textContent = "Open Dashboard";
      }
      if (heroAuth) {
        heroAuth.href = "/dashboard";
        heroAuth.firstChild.textContent = "Open Teacher Dashboard ";
      }
    }
    setText("stat-students", db.students_count ?? 0);
    setText("stat-today", db.today_attendance_count ?? 0);
    setText("stat-images", model.dataset_images ?? 0);
    setText("stat-model", model.trained ? "Trained" : "Ready to Train");
    setText("stat-db-path", db.database_path || "models/frs.db");
    setText("stat-components", `${model.n_components ?? 20} eigenvectors`);
    setText("stat-img-size", model.image_size || "100x100");
    setText(
      "stat-updated",
      data.timestamp ? `Last checked: ${data.timestamp.replace("T", " ")}` : "Live"
    );

    renderBadge(
      document.getElementById("math-stack-badge"),
      Boolean(model.math_stack_ready),
      "Math Stack Ready",
      "Install Requirements"
    );
    renderLibraries(model.libraries);
  } catch (err) {
    renderServerPill(false);
    setText("stat-students", "—");
    setText("stat-today", "—");
    setText("stat-images", "—");
    setText("stat-model", "Offline");
    setText("stat-updated", "Start Flask server (`python backend/app.py`) for live metrics.");
    renderBadge(
      document.getElementById("math-stack-badge"),
      false,
      "Ready",
      "Server Offline"
    );
    renderLibraries({});
  }
}

document.addEventListener("DOMContentLoaded", () => {
  loadSystemStatus();
  const refreshBtn = document.getElementById("refresh-status-btn");
  if (refreshBtn) {
    refreshBtn.addEventListener("click", () => {
      refreshBtn.disabled = true;
      loadSystemStatus().finally(() => {
        setTimeout(() => {
          refreshBtn.disabled = false;
        }, 300);
      });
    });
  }
});
