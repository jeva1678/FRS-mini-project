/**
 * FRS — Teacher Login & Registration handler
 */

const tabLogin = document.getElementById("tab-login");
const tabRegister = document.getElementById("tab-register");
const loginForm = document.getElementById("login-form");
const registerForm = document.getElementById("register-form");
const alertBox = document.getElementById("auth-alert");

const ACTIVE_TAB_CLASS =
  "rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-sm transition";
const INACTIVE_TAB_CLASS =
  "rounded-lg px-4 py-2.5 text-sm font-semibold text-slate-400 transition hover:text-white";

function showAlert(message, type = "error") {
  if (!alertBox) return;
  alertBox.textContent = message;
  alertBox.className =
    type === "success"
      ? "mb-5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300"
      : "mb-5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-300";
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

// Open register tab directly when visiting /login#register
if (window.location.hash === "#register") {
  switchTab("register");
}

// Show/hide password toggle
document.querySelectorAll("[data-toggle-password]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const input = document.getElementById(btn.getAttribute("data-toggle-password"));
    if (!input) return;
    input.type = input.type === "password" ? "text" : "password";
  });
});

// Password strength meter for registration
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
  return next.startsWith("/") && !next.startsWith("//") ? next : "";
}

// Sign In submit
loginForm?.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearAlert();

  const submitBtn = document.getElementById("login-submit");
  const username = document.getElementById("login-username").value.trim();
  const password = document.getElementById("login-password").value;

  if (!username || !password) {
    showAlert("Please enter both your username and password.");
    return;
  }

  submitBtn.disabled = true;
  const originalLabel = submitBtn.innerHTML;
  submitBtn.textContent = "Signing in…";

  try {
    const response = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password, next: getNextParam() }),
    });
    const data = await response.json();

    if (!response.ok) {
      showAlert(data.error || "Invalid username or password.");
      return;
    }

    showAlert(`Welcome back, ${data.teacher.full_name}! Redirecting…`, "success");
    window.location.href = data.redirect || "/dashboard";
  } catch (err) {
    showAlert("Unable to reach server. Make sure the Flask backend is running.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.innerHTML = originalLabel;
  }
});

// Register New Teacher submit
registerForm?.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearAlert();

  const submitBtn = document.getElementById("register-submit");
  const fullName = document.getElementById("reg-fullname").value.trim();
  const username = document.getElementById("reg-username").value.trim();
  const department = document.getElementById("reg-department").value.trim() || "Mathematics";
  const password = document.getElementById("reg-password").value;
  const confirm = document.getElementById("reg-confirm").value;

  if (fullName.length < 2) {
    showAlert("Please enter your full name (at least 2 characters).");
    return;
  }
  if (!/^[A-Za-z0-9_.-]{3,32}$/.test(username)) {
    showAlert("Username must be 3–32 characters (letters, numbers, '.', '_', or '-').");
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
  submitBtn.textContent = "Creating account…";

  try {
    const response = await fetch("/api/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        full_name: fullName,
        username,
        department,
        password,
      }),
    });
    const data = await response.json();

    if (!response.ok) {
      showAlert(data.error || "Could not register account.");
      return;
    }

    showAlert("Account created! Redirecting to dashboard…", "success");
    window.location.href = data.redirect || "/dashboard";
  } catch (err) {
    showAlert("Unable to reach server. Make sure the Flask backend is running.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.innerHTML = originalLabel;
  }
});
