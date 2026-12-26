/**
 * FRS — Teacher Login & Sign Up handler (Firebase Authentication)
 */

const tabLogin = document.getElementById("tab-login");
const tabRegister = document.getElementById("tab-register");
const loginForm = document.getElementById("login-form");
const registerForm = document.getElementById("register-form");
const alertBox = document.getElementById("auth-alert");
const switchToSignupBtn = document.getElementById("switch-to-signup-btn");

const ACTIVE_TAB_CLASS =
  "rounded-[4px] bg-[#0047ff] px-4 py-2 text-xs font-semibold uppercase tracking-wider text-white transition";
const INACTIVE_TAB_CLASS =
  "rounded-[4px] px-4 py-2 text-xs font-semibold uppercase tracking-wider text-slate-600 transition hover:text-[#0b0f19]";

let isSubmittingAuth = false;

function whenFrsAuthReady() {
  if (window.frsAuth) return Promise.resolve(window.frsAuth);
  return new Promise((resolve) => {
    window.addEventListener("frs-auth-ready", () => resolve(window.frsAuth), { once: true });
  });
}

function showAlert(message, type = "error", title = "") {
  if (!alertBox) return;

  const variants = {
    success: {
      box: "mb-5 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3.5 text-sm text-emerald-800",
      titleColor: "text-emerald-900",
      icon: `<svg class="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" /></svg>`,
    },
    pending: {
      box: "mb-5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3.5 text-sm text-amber-800",
      titleColor: "text-amber-900",
      icon: `<svg class="mt-0.5 h-4 w-4 shrink-0 text-amber-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" /></svg>`,
    },
    denied: {
      box: "mb-5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3.5 text-sm text-rose-800",
      titleColor: "text-rose-900",
      icon: `<svg class="mt-0.5 h-4 w-4 shrink-0 text-rose-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M18.364 18.364A9 9 0 005.636 5.636m12.728 12.728A9 9 0 015.636 5.636m12.728 12.728L5.636 5.636" /></svg>`,
    },
    error: {
      box: "mb-5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3.5 text-sm text-rose-700",
      titleColor: "text-rose-900",
      icon: `<svg class="mt-0.5 h-4 w-4 shrink-0 text-rose-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" /></svg>`,
    },
  };

  const v = variants[type] || variants.error;
  alertBox.className = v.box;
  alertBox.innerHTML = "";

  const wrap = document.createElement("div");
  wrap.className = "flex items-start gap-2.5";
  wrap.innerHTML = v.icon;

  const body = document.createElement("div");
  body.className = "min-w-0 flex-1";
  if (title) {
    const heading = document.createElement("p");
    heading.className = `font-semibold ${v.titleColor}`;
    heading.textContent = title;
    body.appendChild(heading);
  }
  const msgEl = document.createElement("p");
  msgEl.className = title ? "mt-0.5 text-xs leading-relaxed" : "";
  msgEl.textContent = message;
  body.appendChild(msgEl);

  wrap.appendChild(body);
  alertBox.appendChild(wrap);
}

function setSubmitLoading(btn, labelText) {
  if (!btn) return;
  btn.innerHTML = `<svg class="h-4 w-4 animate-spin" viewBox="0 0 24 24" fill="none" aria-hidden="true"><circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="3"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v3a5 5 0 00-5 5H4z"></path></svg><span>${labelText}</span>`;
}

function clearAlert() {
  if (!alertBox) return;
  alertBox.className = "mb-5 hidden";
  alertBox.textContent = "";
}

function switchTab(mode) {
  clearAlert();
  const isLogin = mode === "login";
  loginForm.classList.toggle("hidden", !isLogin);
  registerForm.classList.toggle("hidden", isLogin);
  tabLogin.className = isLogin ? ACTIVE_TAB_CLASS : INACTIVE_TAB_CLASS;
  tabRegister.className = !isLogin ? ACTIVE_TAB_CLASS : INACTIVE_TAB_CLASS;
}

tabLogin?.addEventListener("click", () => switchTab("login"));
tabRegister?.addEventListener("click", () => switchTab("register"));
switchToSignupBtn?.addEventListener("click", () => switchTab("register"));

if (window.location.hash === "#register") {
  switchTab("register");
}

(() => {
  const params = new URLSearchParams(window.location.search);
  if (params.get("logged_out") === "1") {
    window.__frsJustLoggedOut = true;
    params.delete("logged_out");
    const qs = params.toString();
    const cleanUrl = `${window.location.pathname}${qs ? `?${qs}` : ""}${window.location.hash || ""}`;
    try {
      window.history.replaceState(null, "", cleanUrl);
    } catch (_) {}
  }
})();

// Show/hide password toggle
document.querySelectorAll("[data-toggle-password]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const input = document.getElementById(btn.getAttribute("data-toggle-password"));
    if (!input) return;
    input.type = input.type === "password" ? "text" : "password";
  });
});

// Password strength meter for Sign Up
const regPasswordInput = document.getElementById("reg-password");
const strengthBar = document.getElementById("strength-bar");
const strengthLabel = document.getElementById("strength-label");

regPasswordInput?.addEventListener("input", () => {
  const val = regPasswordInput.value;
  let score = 0;
  if (val.length >= 6) score += 1;
  if (val.length >= 10) score += 1;
  if (/[A-Z]/.test(val) && /[a-z]/.test(val)) score += 1;
  if (/\d/.test(val) || /[^A-Za-z0-9]/.test(val)) score += 1;

  const states = [
    { width: "0%", color: "bg-rose-500", text: "Min 6 chars" },
    { width: "25%", color: "bg-rose-500", text: "Weak" },
    { width: "50%", color: "bg-amber-400", text: "Fair" },
    { width: "75%", color: "bg-sky-400", text: "Good" },
    { width: "100%", color: "bg-emerald-400", text: "Strong" },
  ];
  const state = val.length === 0 ? states[0] : states[Math.min(score, 4)];
  strengthBar.className = `h-full rounded-full transition-all duration-300 ${state.color}`;
  strengthBar.style.width = state.width;
  strengthLabel.textContent = state.text;
});

function getNextParam() {
  const params = new URLSearchParams(window.location.search);
  const next = params.get("next") || "";
  if (next.startsWith("/") && !next.startsWith("//") && next !== "/login") {
    return next;
  }
  return "/dashboard";
}

function formatFirebaseAuthError(err) {
  const code = err?.code || "";
  switch (code) {
    case "auth/invalid-credential":
    case "auth/wrong-password":
      return "Incorrect email or password. Please try again.";
    case "auth/user-not-found":
      return "No teacher account found for that email address.";
    case "auth/invalid-email":
      return "Please enter a valid email address.";
    case "auth/user-disabled":
      return "This teacher account has been disabled.";
    case "auth/email-already-in-use":
      return "An account with this email already exists. Please Sign In instead.";
    case "auth/weak-password":
      return "Password is too weak. Please use at least 6 characters.";
    case "auth/too-many-requests":
      return "Too many failed attempts. Please wait a moment and try again.";
    case "auth/network-request-failed":
      return "Network error while contacting Firebase Authentication.";
    default:
      return err?.message || "Authentication failed. Please try again.";
  }
}

// Redirect automatically if already signed in AND approved by admin
whenFrsAuthReady().then((frsAuth) => {
  frsAuth.onAuthChange(async (user) => {
    if (user && !isSubmittingAuth) {
      const status = await frsAuth.checkTeacherAccess(user.email);
      if (status === "approved") {
        await frsAuth.syncBackendSession(user);
        window.location.replace(getNextParam());
      } else if (status === "pending") {
        await frsAuth.logout();
        showAlert(
          "Your teacher account is awaiting administrator verification in Firestore (teacher_access).",
          "pending",
          "Pending Admin Approval"
        );
      } else {
        await frsAuth.logout();
        showAlert(
          "Your email is not authorized for faculty access. Contact the administrator if this is an error.",
          "denied",
          "Access Denied"
        );
      }
    }
  });
});

// Sign In submit (Firebase Email/Password)
loginForm?.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearAlert();

  const submitBtn = document.getElementById("login-submit");
  const email = document.getElementById("login-email").value.trim();
  const password = document.getElementById("login-password").value;

  if (!email || !password) {
    showAlert("Please enter both your email address and password.");
    return;
  }

  submitBtn.disabled = true;
  const originalLabel = submitBtn.innerHTML;
  setSubmitLoading(submitBtn, "Signing in…");
  isSubmittingAuth = true;

  try {
    const frsAuth = await whenFrsAuthReady();
    const user = await frsAuth.loginWithEmail(email, password);
    showAlert(`Welcome back, ${user.email}! Redirecting…`, "success");
    window.location.replace(getNextParam());
  } catch (err) {
    isSubmittingAuth = false;
    if (err?.code === "frs/access-denied") {
      if (err.accessStatus === "pending") {
        showAlert(
          "Your teacher account is awaiting administrator verification in Firestore (teacher_access).",
          "pending",
          "Pending Admin Approval"
        );
      } else {
        showAlert(
          "Your email is not authorized for faculty access. Contact the administrator if this is an error.",
          "denied",
          "Access Denied"
        );
      }
    } else {
      showAlert(formatFirebaseAuthError(err));
    }
  } finally {
    submitBtn.disabled = false;
    submitBtn.innerHTML = originalLabel;
  }
});

// Sign Up / Request Access submit (Firebase Email/Password + pending approval)
registerForm?.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearAlert();

  const submitBtn = document.getElementById("register-submit");
  const fullName = (document.getElementById("reg-name")?.value || "").trim();
  const email = document.getElementById("reg-email").value.trim();
  const password = document.getElementById("reg-password").value;
  const confirm = document.getElementById("reg-confirm").value;

  if (fullName.length < 2) {
    showAlert("Please enter your full name (at least 2 characters).");
    return;
  }
  if (!email || !email.includes("@")) {
    showAlert("Please enter a valid email address.");
    return;
  }
  if (password.length < 6) {
    showAlert("Password must be at least 6 characters.");
    return;
  }
  if (password !== confirm) {
    showAlert("Passwords do not match.");
    return;
  }

  submitBtn.disabled = true;
  const originalLabel = submitBtn.innerHTML;
  setSubmitLoading(submitBtn, "Submitting request…");
  isSubmittingAuth = true;

  try {
    const frsAuth = await whenFrsAuthReady();
    const res = await frsAuth.signupWithEmail(email, password, fullName);
    registerForm.reset();
    if (res?.status === "approved") {
      showAlert(
        "Your email was pre-approved—you can now sign in.",
        "success",
        "Account Created"
      );
    } else {
      showAlert(
        "Your request has been recorded in teacher_access. An administrator must approve your email before you can sign in.",
        "pending",
        "Pending Admin Approval"
      );
    }
  } catch (err) {
    showAlert(formatFirebaseAuthError(err));
  } finally {
    isSubmittingAuth = false;
    submitBtn.disabled = false;
    submitBtn.innerHTML = originalLabel;
  }
});
