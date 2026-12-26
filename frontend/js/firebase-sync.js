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
  getDoc,
  setDoc,
  deleteDoc,
  getDocs,
  serverTimestamp,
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

const ADMIN_EMAIL = "jevahn27@gmail.com";

function normalizeEmail(email) {
  return String(email || "").trim().toLowerCase();
}

function isAdminEmail(email) {
  return normalizeEmail(email) === ADMIN_EMAIL.toLowerCase();
}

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

async function isAdminUserImpl(email) {
  const normalized = normalizeEmail(email);
  if (!normalized) return false;
  if (isAdminEmail(normalized)) return true;

  try {
    const snap = await getDoc(doc(db, "teacher_access", normalized));
    if (!snap.exists()) return false;
    const data = snap.data() || {};
    return String(data.role || "").trim().toLowerCase() === "admin" || data.isAdmin === true;
  } catch (err) {
    console.warn("Firestore isAdminUser check failed:", err);
    return false;
  }
}

async function checkTeacherAccessImpl(email) {
  const normalized = normalizeEmail(email);
  if (!normalized) return "none";
  if (isAdminEmail(normalized)) return "approved";

  try {
    const snap = await getDoc(doc(db, "teacher_access", normalized));
    if (!snap.exists()) return "none";
    const status = String(snap.data()?.status || "").toLowerCase();
    if (status === "approved" || status === "pending" || status === "rejected") {
      return status;
    }
    return "none";
  } catch (err) {
    console.warn("Firestore checkTeacherAccess failed:", err);
    return "none";
  }
}

async function requestTeacherAccessImpl(email, name = "") {
  const normalized = normalizeEmail(email);
  if (!normalized) {
    throw new Error("A valid email address is required to request access.");
  }
  const displayName = String(name || "").trim() || normalized.split("@")[0];
  const docRef = doc(db, "teacher_access", normalized);
  const existingSnap = await getDoc(docRef);
  const existingStatus = existingSnap.exists()
    ? String(existingSnap.data()?.status || "").toLowerCase()
    : "";

  if (existingStatus === "approved") {
    await setDoc(
      docRef,
      {
        email: normalized,
        name: displayName,
        status: "approved",
        updatedAt: serverTimestamp(),
      },
      { merge: true }
    );
    return "approved";
  }

  await setDoc(
    docRef,
    {
      email: normalized,
      name: displayName,
      status: "pending",
      requestedAt: serverTimestamp(),
    },
    { merge: true }
  );
  return "pending";
}

window.frsAuth = {
  app,
  auth,
  syncBackendSession,
  async loginWithEmail(email, password) {
    const cred = await signInWithEmailAndPassword(auth, email, password);
    const accessStatus = await checkTeacherAccessImpl(cred.user.email);
    if (accessStatus !== "approved") {
      await signOut(auth);
      try {
        await fetch("/api/auth/logout", {
          method: "POST",
          credentials: "same-origin",
        });
      } catch (_) {}
      const deniedErr = new Error(
        "Access denied: Your email has not been approved by the administrator yet."
      );
      deniedErr.code = "frs/access-denied";
      deniedErr.accessStatus = accessStatus;
      throw deniedErr;
    }
    await syncBackendSession(cred.user);
    return cred.user;
  },
  async signupWithEmail(email, password, name = "") {
    const cred = await createUserWithEmailAndPassword(auth, email, password);
    const resultingStatus = await requestTeacherAccessImpl(cred.user.email || email, name);
    await signOut(auth);
    try {
      await fetch("/api/auth/logout", {
        method: "POST",
        credentials: "same-origin",
      });
    } catch (_) {}
    return {
      email: cred.user.email || normalizeEmail(email),
      status: resultingStatus,
    };
  },
  async logout() {
    const firebaseSignOutWithTimeout = Promise.race([
      signOut(auth),
      new Promise((resolve) => setTimeout(resolve, 3000)),
    ]);
    const backendLogout = fetch("/api/auth/logout", {
      method: "POST",
      credentials: "include",
      cache: "no-store",
    });
    await Promise.allSettled([firebaseSignOutWithTimeout, backendLogout]);
  },
  onAuthChange(callback) {
    return onAuthStateChanged(auth, callback);
  },
  ADMIN_EMAIL,
  isAdminEmail,
  isAdminUser: isAdminUserImpl,
  checkTeacherAccess: checkTeacherAccessImpl,
  requestTeacherAccess: requestTeacherAccessImpl,
  async getAllAccessRequests() {
    try {
      const snap = await getDocs(collection(db, "teacher_access"));
      const requests = [];
      snap.forEach((docSnap) => {
        const d = docSnap.data() || {};
        requests.push({
          email: normalizeEmail(d.email || docSnap.id),
          name: d.name || "",
          status: String(d.status || "pending").toLowerCase(),
          requestedAt: d.requestedAt || null,
          updatedAt: d.updatedAt || null,
        });
      });
      return requests;
    } catch (err) {
      console.warn("Firestore getAllAccessRequests failed:", err);
      return [];
    }
  },
  async setTeacherAccessStatus(email, status) {
    const normalized = normalizeEmail(email);
    const nextStatus = String(status || "").trim().toLowerCase();
    if (!normalized) {
      throw new Error("Email is required.");
    }
    if (nextStatus !== "approved" && nextStatus !== "rejected") {
      throw new Error("Status must be 'approved' or 'rejected'.");
    }
    await setDoc(
      doc(db, "teacher_access", normalized),
      {
        email: normalized,
        status: nextStatus,
        updatedAt: serverTimestamp(),
      },
      { merge: true }
    );
    return nextStatus;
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
    const rawTrimmed = String(rollNumber || "").trim();
    if (!roll) return false;
    const targets = [
      deleteDoc(doc(db, "students", roll)),
      deleteDoc(doc(db, "students_embeddings", roll)),
    ];
    if (rawTrimmed && rawTrimmed !== roll) {
      targets.push(
        deleteDoc(doc(db, "students", rawTrimmed)),
        deleteDoc(doc(db, "students_embeddings", rawTrimmed))
      );
    }
    const results = await Promise.allSettled(targets);
    const rejected = results.find(
      (r) => r.status === "rejected" && r.reason?.code !== "not-found"
    );
    if (rejected) {
      console.warn("Firestore deleteStudentFromCloud partial error:", rejected.reason);
      throw rejected.reason;
    }
    return true;
  },

  async saveStudentEmbeddingsToCloud(student) {
    if (!student) return false;
    const roll = String(student.roll_no || student.roll_number || "").trim().toUpperCase();
    if (!roll) return false;

    try {
      const bundle = window.loadSyncBundle?.() || {};
      const rawDescriptors = Array.isArray(student.descriptors)
        ? student.descriptors
        : Array.isArray(bundle?.embeddings?.[roll])
          ? bundle.embeddings[roll]
          : [];

      // Firestore does not allow nested arrays (number[][]); wrap each 128-D vector as { v: number[] }
      const wrappedDescriptors = rawDescriptors
        .filter((vec) => Array.isArray(vec) && vec.length === 128)
        .map((vec) => ({ v: vec.map((n) => Number(n)) }));

      await setDoc(
        doc(db, "students_embeddings", roll),
        {
          roll_no: roll,
          roll_number: roll,
          name: student.name || "",
          section: student.section || "",
          department: student.department || "Mathematics",
          descriptor_count: wrappedDescriptors.length,
          descriptors: wrappedDescriptors,
          updated_at: new Date().toISOString(),
        },
        { merge: true }
      );
      return true;
    } catch (err) {
      console.warn("Firestore saveStudentEmbeddingsToCloud failed:", err);
      return false;
    }
  },

  async saveAttendanceToCloud(record) {
    if (!record) return false;
    const roll = String(record.roll_no || record.roll_number || "").trim().toUpperCase();
    const recDate = String(record.date || "").trim().slice(0, 10);
    if (!roll || !/^\d{4}-\d{2}-\d{2}$/.test(recDate)) return false;

    try {
      const docId = `${recDate}_${roll}`;
      const docRef = doc(db, "attendance", docId);
      const nextStatus = record.status || "Present";
      const rawTime = String(record.time || "").trim();
      let preservedTime = rawTime && rawTime !== "—" && rawTime !== "--" ? rawTime : "--";
      let preservedConfidence = record.confidence ?? null;
      try {
        const existingSnap = await getDoc(docRef);
        if (existingSnap.exists()) {
          const existingData = existingSnap.data() || {};
          if (existingData.status === nextStatus) {
            if (existingData.time && existingData.time !== "—" && existingData.time !== "--") {
              preservedTime = existingData.time;
            }
            if (existingData.confidence !== undefined && existingData.confidence !== null) {
              preservedConfidence = existingData.confidence;
            }
          }
        } else {
          // Check legacy `${roll}_${recDate}` doc ID solely to preserve original IST timestamp & confidence
          const legacySnap = await getDoc(doc(db, "attendance", `${roll}_${recDate}`));
          if (legacySnap.exists()) {
            const legacyData = legacySnap.data() || {};
            if (legacyData.status === nextStatus) {
              if (legacyData.time && legacyData.time !== "—" && legacyData.time !== "--") {
                preservedTime = legacyData.time;
              }
              if (legacyData.confidence !== undefined && legacyData.confidence !== null) {
                preservedConfidence = legacyData.confidence;
              }
            }
          }
        }
      } catch (_) {}

      await setDoc(
        docRef,
        {
          roll_no: roll,
          roll_number: roll,
          name: record.name || "",
          section: record.section || "",
          date: recDate,
          time: preservedTime,
          status: nextStatus,
          confidence: preservedConfidence,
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

  async clearAllAttendanceFromCloud() {
    try {
      const snap = await getDocs(collection(db, "attendance"));
      const deletions = [];
      snap.forEach((docSnap) => {
        deletions.push(deleteDoc(doc(db, "attendance", docSnap.id)));
      });
      await Promise.all(deletions);
      return { ok: true, deletedCount: deletions.length };
    } catch (err) {
      console.warn("Firestore clearAllAttendanceFromCloud failed:", err);
      return { ok: false, deletedCount: 0 };
    }
  },

  async loadAllFromCloud() {
    try {
      const [studentsSnap, embeddingsSnap, attendanceSnap] = await Promise.all([
        getDocs(collection(db, "students")),
        getDocs(collection(db, "students_embeddings")),
        getDocs(collection(db, "attendance")),
      ]);

      const students = [];
      const dataset = {};
      const embeddings = {};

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

      embeddingsSnap.forEach((docSnap) => {
        const d = docSnap.data() || {};
        const roll = String(d.roll_no || d.roll_number || docSnap.id || "").trim().toUpperCase();
        if (!roll) return;
        const rawList = Array.isArray(d.descriptors) ? d.descriptors : [];
        const vectors = rawList
          .map((item) => (Array.isArray(item) ? item : item?.v))
          .filter((vec) => Array.isArray(vec) && vec.length === 128);
        if (vectors.length > 0) {
          embeddings[roll] = vectors;
        }
      });

      const attendanceByKey = new Map();
      attendanceSnap.forEach((docSnap) => {
        const d = docSnap.data() || {};
        const roll = String(d.roll_no || d.roll_number || "").trim().toUpperCase();
        const recDate = String(d.date || "").trim().slice(0, 10);
        if (!roll || !recDate) return;
        const key = `${recDate}_${roll}`;
        const candidate = {
          roll_no: roll,
          roll_number: roll,
          name: d.name || "",
          section: d.section || "",
          date: recDate,
          time: d.time && d.time !== "—" ? String(d.time).trim() : "",
          status: d.status || "Present",
          confidence: d.confidence ?? null,
          distance: d.distance ?? null,
        };
        const prev = attendanceByKey.get(key);
        if (!prev) {
          attendanceByKey.set(key, candidate);
        } else if (docSnap.id === key) {
          // Prefer canonical `${date}_${roll}` doc while preserving existing check-in time
          if (prev.time && prev.status === candidate.status) {
            candidate.time = prev.time;
          }
          attendanceByKey.set(key, candidate);
        }
      });

      const attendance = Array.from(attendanceByKey.values());
      attendance.sort((a, b) => `${b.date} ${b.time}`.localeCompare(`${a.date} ${a.time}`));

      const existingBundle = window.loadSyncBundle?.() || {};
      window.saveLocalAttendanceRecords?.(attendance);
      window.saveSyncBundle?.({
        ...existingBundle,
        students,
        dataset,
        embeddings,
        attendance,
        model_b64: null,
      });

      if (students.length > 0 || attendance.length > 0) {
        await window.syncModelToBackendIfNeeded?.();
      }

      return {
        ok: true,
        studentsCount: students.length,
        embeddingsCount: Object.keys(embeddings).length,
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
