/* FRS — Safe Service Worker Registration & Install App Prompt Handler */
(function () {
  if (typeof window === "undefined") return;

  const isStandalone = () =>
    Boolean(
      (window.matchMedia && window.matchMedia("(display-mode: standalone)").matches) ||
        window.navigator.standalone === true
    );

  const isIosSafari = () => {
    const ua = window.navigator.userAgent || "";
    const isIos = /iPad|iPhone|iPod/.test(ua) && !window.MSStream;
    const isSafari = /Safari/.test(ua) && !/CriOS|FxiOS|OPiOS|EdgiOS/.test(ua);
    return isIos && isSafari;
  };

  function getInstallButtons() {
    return Array.from(document.querySelectorAll("[data-install-app]"));
  }

  function setInstallButtonsVisible(visible) {
    getInstallButtons().forEach((btn) => {
      btn.classList.toggle("hidden", !visible);
      btn.classList.toggle("inline-flex", visible);
    });
  }

  function showInstalledToast(message) {
    if (typeof window.showToast === "function") {
      window.showToast(message, "success");
      return;
    }
    const toast = document.createElement("div");
    toast.setAttribute("role", "status");
    toast.textContent = message;
    toast.className =
      "fixed bottom-5 right-5 z-50 rounded-xl border border-emerald-200 bg-white px-4 py-2.5 text-xs font-semibold text-emerald-700 shadow-lg";
    document.body.appendChild(toast);
    setTimeout(() => toast.remove(), 3200);
  }

  // Register root-scope service worker safely on HTTPS or localhost
  if ("serviceWorker" in navigator) {
    const host = window.location.hostname;
    const isLocal = host === "localhost" || host === "127.0.0.1" || host === "[::1]";
    const isHttps = window.location.protocol === "https:";
    if (isHttps || isLocal) {
      window.addEventListener("load", () => {
        navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch((err) => {
          console.warn("FRS service worker registration skipped:", err);
        });
      });
    }
  }

  // Handle Install App prompt lifecycle
  let deferredInstallPrompt = null;

  if (isStandalone()) {
    setInstallButtonsVisible(false);
    return;
  }

  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    deferredInstallPrompt = event;
    if (!isStandalone()) {
      setInstallButtonsVisible(true);
    }
  });

  window.addEventListener("appinstalled", () => {
    deferredInstallPrompt = null;
    setInstallButtonsVisible(false);
    showInstalledToast("FRS installed");
  });

  document.addEventListener("DOMContentLoaded", () => {
    getInstallButtons().forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!deferredInstallPrompt) return;
        btn.disabled = true;
        try {
          await deferredInstallPrompt.prompt();
          await deferredInstallPrompt.userChoice;
        } catch (err) {
          console.warn("Install prompt dismissed or failed:", err);
        } finally {
          deferredInstallPrompt = null;
          setInstallButtonsVisible(false);
          btn.disabled = false;
        }
      });
    });

    // Optional dismissible iOS Safari tip (since iOS does not fire beforeinstallprompt)
    const iosTip = document.querySelector("[data-ios-install-tip]");
    if (iosTip && isIosSafari()) {
      let dismissed = false;
      try {
        dismissed = localStorage.getItem("frs_ios_tip_dismissed") === "1";
      } catch (_) {}
      if (!dismissed) {
        iosTip.classList.remove("hidden");
        iosTip.classList.add("flex");
        iosTip.querySelector("[data-dismiss-ios-tip]")?.addEventListener("click", () => {
          iosTip.classList.add("hidden");
          iosTip.classList.remove("flex");
          try {
            localStorage.setItem("frs_ios_tip_dismissed", "1");
          } catch (_) {}
        });
      }
    }
  });
})();
