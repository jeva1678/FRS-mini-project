/**
 * FRS — Firebase App & Authentication Integration
 * Initializes Firebase Web SDK v13.5.1 and exposes auth helpers on window.frsAuth.
 */

import { initializeApp } from "https://www.gstatic.com/firebasejs/13.5.1/firebase-app.js";
import {
  getAuth,
  signInWithEmailAndPassword,
  createUserWithEmailAndPassword,
  signOut,
  onAuthStateChanged,
} from "https://www.gstatic.com/firebasejs/13.5.1/firebase-auth.js";

const firebaseConfig = {
  apiKey: "AIzaSyBBgIN-TqGSolp_RbmE6qJpf6ywQ2aoK1I",
  authDomain: "frs-mini-project-ebe86.firebaseapp.com",
  projectId: "frs-mini-project-ebe86",
  storageBucket: "frs-mini-project-ebe86.firebasestorage.app",
  messagingSenderId: "382205411744",
  appId: "1:382205411744:web:19e54af7988476645424c5",
  measurementId: "G-D1YL3335CJ",
};

const app = initializeApp(firebaseConfig);
const auth = getAuth(app);

async function syncBackendSession(user) {
  if (!user) return false;
  try {
    const idToken = await user.getIdToken();
    const res = await fetch("/api/auth/firebase-session", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        uid: user.uid,
        email: user.email || "",
        displayName: user.displayName || "",
        idToken,
      }),
    });
    return res.ok;
  } catch (_) {
    return false;
  }
}

window.frsAuth = {
  app,
  auth,
  syncBackendSession,
  async loginWithEmail(email, password) {
    const cred = await signInWithEmailAndPassword(auth, email, password);
    await syncBackendSession(cred.user);
    return cred.user;
  },
  async signupWithEmail(email, password) {
    const cred = await createUserWithEmailAndPassword(auth, email, password);
    await syncBackendSession(cred.user);
    return cred.user;
  },
  async logout() {
    await signOut(auth);
    try {
      await fetch("/api/auth/logout", {
        method: "POST",
        credentials: "same-origin",
      });
    } catch (_) {}
  },
  onAuthChange(callback) {
    return onAuthStateChanged(auth, callback);
  },
};

window.dispatchEvent(new CustomEvent("frs-auth-ready", { detail: window.frsAuth }));
