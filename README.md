# FRS — Face Recognition System (College Mathematics Mini-Project)

A web-based **Face Recognition System (FRS)** demonstrating **Principal Component Analysis (PCA) / Eigenfaces** using linear algebra, Singular Value Decomposition (SVD), and distance-based classification in face space.

Built with **Python (Flask)**, **SQLite**, **OpenCV**, **NumPy**, **scikit-learn**, and vanilla **HTML / CSS / JavaScript** (no external CDN dependencies — works offline in college labs).

---

## Features

- **Teacher Authentication (`/login` & `/register`)**
  - Separate login page with username/password authentication and hashed passwords (`werkzeug.security`).
  - Default seeded teacher account: **`teacher`** / **`admin123`**.
  - Register new teacher accounts directly from the **Register Teacher** tab (or `/register`).
  - All dashboard pages, dataset images, and API endpoints are protected by Flask sessions, with a **Logout** button in the sidebar.
- **Teacher Dashboard (3 Main Tabs)**
  - **Enroll Student** — register students, upload photos or capture live webcam bursts (1 or 5 frames), view registered student cards, and train/tune the PCA (Eigenfaces) model.
  - **Take Attendance** — recognize single or multiple faces via webcam (manual or auto-scan) or photo upload, compare Euclidean or Cosine distance, view PCA reconstruction, and auto-mark daily attendance.
  - **Review Attendance** — view KPI cards, filter attendance records by date, add manual entries, remove records, export **CSV**, and expand the **PCA / Eigenfaces Math Lab** (Mean Face, Top 12 Eigenfaces, Scree Plot, 2D PCA Scatter Plot, and live `k`-component face reconstruction).

---

## Project Structure

```text
FRS Mini Project/
├── app.py                  # Flask server & REST API endpoints
├── database.py             # SQLite schema initialization & CRUD helpers
├── face_engine.py          # OpenCV face detection + PCA (Eigenfaces) engine
├── requirements.txt        # Python dependencies
├── README.md               # Setup and usage instructions
├── dataset/                # Student face images stored in dataset/<roll_no>/
│   └── .gitkeep
├── templates/
│   ├── login.html          # Teacher login & registration page (/login, /register)
│   └── index.html          # Protected Teacher Dashboard (3 main tabs)
└── static/
    ├── css/
    │   └── style.css       # Clean academic-tech stylesheet
    └── js/
        └── app.js          # Frontend logic, webcam capture & Canvas charts
```

*(Runtime files created automatically: `frs.db` and `eigenfaces_model.npz`.)*

---

## Mathematical Overview

1. **Data Matrix:** Each `100×100` grayscale face is flattened into $x_i \in \mathbb{R}^{10000}$ and stacked into $X \in \mathbb{R}^{N \times 10000}$.
2. **Mean Face & Centering:**
   $$\mu = \frac{1}{N}\sum_{i=1}^{N} x_i, \qquad A = X - \mathbf{1}\mu^T$$
3. **SVD / Eigenfaces:**
   $$A = U \Sigma V^T, \qquad \lambda_j = \frac{\sigma_j^2}{N - 1}$$
   The top $k$ rows of $V$ form the orthonormal Eigenface basis $V_k \in \mathbb{R}^{k \times 10000}$.
4. **Projection & Reconstruction:**
   $$w = (x - \mu)V_k^T \in \mathbb{R}^k, \qquad \hat{x}_k = \mu + w V_k$$
5. **Classification:** Compare $w$ to enrolled projections $w_i$ using Euclidean distance $\|w - w_i\|_2$ or Cosine distance $1 - \frac{w \cdot w_i}{\|w\|\|w_i\|}$. Reject as *Unknown* when above the threshold.

---

## Running Locally

### 1. Check Python Version
Python **3.9+** is recommended:
```powershell
python --version
```

### 2. Create & Activate a Virtual Environment
On Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.\.venv\Scripts\activate.bat` in Command Prompt.)*

On macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Start the Application
```bash
python app.py
```

Open your browser and visit:
```text
http://127.0.0.1:5000
```

---

## Quick Demo Walkthrough

1. Open `http://127.0.0.1:5000` (you'll be redirected to `/login`).
2. Sign in with **`teacher`** / **`admin123`**, or click **Register Teacher** to create your own account.
3. **Enroll Student** → register 2+ students, upload 3–10 photos (or capture via webcam), then click **Train PCA Model**.
4. **Take Attendance** → start the webcam or upload a photo to recognize faces and automatically mark daily attendance.
5. **Review Attendance** → filter/export CSV records, add manual entries, or expand **PCA / Eigenfaces Math Lab** for viva visualizations.

---

## Troubleshooting

- **No face detected:** Ensure good frontal lighting and that the face isn't heavily tilted. For pre-cropped datasets, tick *"Use full image if Haar Cascade finds no face"*.
- **Webcam won't start:** Allow browser camera permission for `http://127.0.0.1:5000`.
- **Too many "Unknown" results:** Lower strictness by increasing the Euclidean threshold slider (e.g. `3200–4000`) or switch to **Cosine Distance** (try threshold `0.35–0.45`).
- **False positives:** Add more varied photos per student, retrain the model, and decrease the threshold.
