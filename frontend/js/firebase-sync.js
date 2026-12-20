/**
 * FRS — Firebase App, Authentication & Firestore Cloud Sync
 * Uses Firebase Web SDK CDN v13.5.1 and exposes window.frsAuth and window.frsCloud.
 */

import { initializeApp, getApps, getApp } from "https://www.gstatic.com/firebasejs/13.5.1/firebase-app.js";
import {
  getAuth,
  signInWithEmailAndPassword,
  createUserWithEmailAndPassword,
  signOut,
  onAuthStateChanged,
} from "https://www.gstatic.com/firebasejs/13.5.1/firebase-auth.js";
import {
  getFirestore,
  collection,
  doc,
  setDoc,
  deleteDoc,
  getDocs,
} from "https://www.gstatic.com/firebasejs/13.5.1/firebase-firestore.js";

const firebaseConfig = {
  apiKey: "AIzaSyBBgIN-TqGSolp_RbmE6qJpf6ywQ2aoK1I",
  authDomain: "frs-mini-project-ebe86.firebaseapp.com",
  projectId: "frs-mini-project-ebe86",
  storageBucket: "frs-mini-project-ebe86.firebasestorage.app",
  messagingSenderId: "382205411744",
  appId: "1:382205411744:web:19e54af7988476645424c5",
  measurementId: "G-D1YL3335CJ",
};

const app = getApps().length ? getApp() : initializeApp(firebaseConfig);
const auth = getAuth(app);
const db = getFirestore(app);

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

window.frsCloud = {
  db,
  async saveStudentToCloud(student) {
    if (!student) return false;
    const roll = String(student.roll_no || student.roll_number || "").trim().toUpperCase();
    if (!roll) return false;

    try {
      const bundle = window.loadSyncBundle?.() || {};
      const samples = Array.isArray(student.samples)
        ? student.samples
        : Array.isArray(student.face_samples)
          ? student.face_samples
          : Array.isArray(bundle?.dataset?.[roll])
            ? bundle.dataset[roll]
            : [];

      await setDoc(
        doc(db, "students", roll),
        {
          id: student.id ?? null,
          roll_no: roll,
          roll_number: roll,
          name: student.name || "",
          section: student.section || "",
          department: student.department || "Mathematics",
          semester: student.semester || "",
          sample_count: Number(student.sample_count ?? samples.length),
          samples,
          created_at: student.created_at || new Date().toISOString(),
          updated_at: new Date().toISOString(),
        },
        { merge: true }
      );
      return true;
    } catch (err) {
      console.warn("Firestore saveStudentToCloud failed:", err);
      return false;
    }
  },

  async deleteStudentFromCloud(rollNumber) {
    const roll = String(rollNumber || "").trim().toUpperCase();
    if (!roll) return false;
    try {
      await deleteDoc(doc(db, "students", roll));
      return true;
    } catch (err) {
      console.warn("Firestore deleteStudentFromCloud failed:", err);
      return false;
    }
  },

  async saveAttendanceToCloud(record) {
    if (!record) return false;
    const roll = String(record.roll_no || record.roll_number || "").trim().toUpperCase();
    const recDate = String(record.date || "").trim();
    if (!roll || !recDate) return false;

    try {
      const docId = `${roll}_${recDate}`;
      await setDoc(
        doc(db, "attendance", docId),
        {
          roll_no: roll,
          roll_number: roll,
          name: record.name || "",
          section: record.section || "",
          date: recDate,
          time: record.time || "",
          status: record.status || "Present",
          confidence: record.confidence ?? null,
          distance: record.distance ?? null,
          updated_at: new Date().toISOString(),
        },
        { merge: true }
      );
      return true;
    } catch (err) {
      console.warn("Firestore saveAttendanceToCloud failed:", err);
      return false;
    }
  },

  async loadAllFromCloud() {
    try {
      const [studentsSnap, attendanceSnap] = await Promise.all([
        getDocs(collection(db, "students")),
        getDocs(collection(db, "attendance")),
      ]);

      const students = [];
      const dataset = {};

      studentsSnap.forEach((docSnap) => {
        const d = docSnap.data() || {};
        const roll = String(d.roll_no || d.roll_number || docSnap.id || "").trim().toUpperCase();
        if (!roll) return;
        const samples = Array.isArray(d.samples) ? d.samples : [];
        if (samples.length > 0) {
          dataset[roll] = samples;
        }
        students.push({
          id: d.id ?? null,
          roll_no: roll,
          name: d.name || roll,
          section: d.section || "",
          department: d.department || "Mathematics",
          semester: d.semester || "",
          sample_count: Number(d.sample_count ?? samples.length),
          created_at: d.created_at || "",
        });
      });

      const attendance = [];
      attendanceSnap.forEach((docSnap) => {
        const d = docSnap.data() || {};
        const roll = String(d.roll_no || d.roll_number || "").trim().toUpperCase();
        const recDate = String(d.date || "").trim();
        if (!roll || !recDate) return;
        attendance.push({
          roll_no: roll,
          roll_number: roll,
          name: d.name || "",
          section: d.section || "",
          date: recDate,
          time: d.time || "",
          status: d.status || "Present",
          confidence: d.confidence ?? null,
          distance: d.distance ?? null,
        });
      });

      attendance.sort((a, b) => `${b.date} ${b.time}`.localeCompare(`${a.date} ${a.time}`));

      if (students.length > 0 || attendance.length > 0) {
        const existingBundle = window.loadSyncBundle?.() || {};
        const nextStudents = students.length > 0 ? students : existingBundle.students || [];
        const nextDataset =
          Object.keys(dataset).length > 0 ? dataset : existingBundle.dataset || {};
        const nextAttendance =
          attendance.length > 0 ? attendance : existingBundle.attendance || [];

        window.saveLocalAttendanceRecords?.(nextAttendance);
        window.saveSyncBundle?.({
          ...existingBundle,
          students: nextStudents,
          dataset: nextDataset,
          attendance: nextAttendance,
          model_b64: null,
        });

        await window.syncModelToBackendIfNeeded?.();
      }

      return {
        ok: true,
        studentsCount: students.length,
        attendanceCount: attendance.length,
      };
    } catch (err) {
      console.warn("Firestore loadAllFromCloud failed:", err);
      return { ok: false, studentsCount: 0, attendanceCount: 0 };
    }
  },
};

window.dispatchEvent(new CustomEvent("frs-auth-ready", { detail: window.frsAuth }));
window.dispatchEvent(new CustomEvent("frs-cloud-ready", { detail: window.frsCloud }));
