# FRS — Eigenface Attendance System

A full-stack **Facial Recognition System (FRS)** web application built as a college **Department of Mathematics** mini-project. It demonstrates **Principal Component Analysis (PCA) / Eigenfaces** for dimensionality reduction, facial feature extraction, and automated attendance tracking.

## Tech Stack

- **Backend:** Python + Flask
- **Database:** SQLite (`models/frs.db`)
- **Recognition Math:** OpenCV, NumPy, Scikit-Learn (`PCA`)
- **Frontend:** HTML, CSS, JavaScript + Tailwind CSS (CDN)

## Folder Structure

```text
FRS Mini Project/
├── backend/
│   ├── __init__.py
│   ├── app.py               # Flask server, auth guards & REST API endpoints
│   ├── auth.py              # Session validation, secret key & login decorators
│   ├── database.py          # SQLite schema (teachers, students, attendance) & helpers
│   ├── eigenface_engine.py  # Haar Cascades, covariance-matrix PCA & Euclidean matching
│   └── liveness.py          # Server-side Blink & Head-Turn anti-spoofing tracker
├── frontend/
│   ├── index.html           # Landing page: FRS — Eigenface Attendance System
│   ├── login.html           # Dedicated teacher login & registration page
│   ├── dashboard.html       # Protected Teacher Dashboard with 4 sidebar tabs
│   ├── css/
│   │   └── styles.css       # Custom visual accents & grid background
│   └── js/
│       ├── main.js          # Landing page live API status hydration
│       ├── login.js         # Teacher sign-in & registration logic
│       └── dashboard.js     # Sidebar tabs, enrollment, attendance & math lab
├── dataset/                 # Student face images (organized per roll number)
├── models/                  # Trained PCA model artifacts & SQLite database
├── requirements.txt
└── README.md
```

## Quick Start

1. **Create and activate a virtual environment** (Python 3.10+ recommended):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the server:**

   ```powershell
   python backend/app.py
   ```

4. **Open in your browser:**

   - Landing page: [http://127.0.0.1:5000](http://127.0.0.1:5000)
   - Teacher login: [http://127.0.0.1:5000/login](http://127.0.0.1:5000/login)
   - Default seeded teacher account: **`admin` / `frs2026`** (password stored hashed in SQLite via `werkzeug.security`)

## Routes & API Endpoints

### Pages
| Route | Auth | Description |
| --- | --- | --- |
| `/` | Public | Landing page (`FRS — Eigenface Attendance System`) |
| `/login` | Public | Teacher Sign In & Register New Teacher |
| `/dashboard` | Protected | Teacher Dashboard (`Enroll Student`, `Take Attendance`, `Review Attendance`, `Math Lab (Eigenfaces)`) |
| `/enroll`, `/attendance`, `/review`, `/math-lab` | Protected | Convenience redirects to the corresponding dashboard tab |
| `/logout` | Public | Clears the teacher session and returns to `/login` |

### API
| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/api/health` | Public | Server health check |
| `GET` | `/api/status` | Public | Aggregate database, dataset, model, and library status |
| `POST` | `/api/auth/login` | Public | Authenticate teacher and issue `HttpOnly` session cookie |
| `POST` | `/api/auth/register` | Public | Register a new teacher with hashed password |
| `POST` | `/api/auth/logout` | Public | End current session |
| `GET` | `/api/auth/me` | Protected | Current logged-in teacher profile |
| `GET` / `POST` | `/api/students` | Protected | List or enroll students |
| `DELETE` | `/api/students/<id>` | Protected | Remove student, delete `/dataset/<roll_no>/`, and retrain PCA |
| `POST` | `/api/enroll/validate` | Protected | Validate Name, Roll Number & Section before capture |
| `POST` | `/api/enroll/detect` | Protected | Live OpenCV Haar Cascade face detection overlay |
| `POST` | `/api/enroll/sample` | Protected | Align, resize (`100×100`), normalize, and flatten one sample |
| `POST` | `/api/enroll/complete` | Protected | Save 20 matrices/vectors to `/dataset/<roll_no>/`, store SQLite record, and auto-retrain PCA |
| `GET` | `/api/attendance` | Protected | Filterable attendance history (`?date=`, `?start_date=`, `?end_date=`, `?q=`) + KPI summary |
| `GET` | `/api/attendance/summary` | Protected | KPI summary: total students, today's %, and students below 75% |
| `PATCH` | `/api/attendance/<id>` | Protected | Toggle an existing attendance record between Present and Absent |
| `PUT` | `/api/attendance/override` | Protected | Manual override upsert for any student and date (`Present` / `Absent`) |
| `GET` | `/api/attendance/export` | Protected | Download filtered CSV attendance report (single date or date range) |
| `GET` | `/api/attendance/today` | Protected | List today's attendance records |
| `POST` | `/api/attendance/session/start` | Protected | Start live attendance & Anti-Spoofing liveness challenge |
| `POST` | `/api/attendance/session/stop` | Protected | Stop active session and clear liveness state |
| `POST` | `/api/attendance/session/next-challenge` | Protected | Issue a fresh Blink / Head-Turn prompt for the next student |
| `POST` | `/api/attendance/recognize` | Protected | Project live faces into Face Space, verify liveness & auto-mark Present |
| `POST` | `/api/attendance/mark` | Protected | Manual fallback attendance entry |
| `GET` | `/api/math/status` | Protected | Eigenface PCA configuration and math-stack versions |
| `GET` | `/api/math/student-matrix/<roll_no>` | Protected | Student's `100×100` face matrix, `10×10` intensity grid & stats |
| `GET` | `/api/math/eigenfaces` | Protected | Class Mean Face, top 6 Eigenfaces & Eigenvalues variance chart data |
| `POST` | `/api/math/retrain` | Protected | Manually retrain Eigenfaces (PCA) from `/dataset/*` |

## Mathematical Basis (Eigenfaces via PCA)

1. **Mean Centering:** Flatten each grayscale face image into a vector $x_i \in \mathbb{R}^{d}$, compute $\mu = \frac{1}{N}\sum x_i$, and center $\Phi_i = x_i - \mu$.
2. **Covariance & SVD:** Form the centered matrix $A = [\Phi_1, \dots, \Phi_N]$ and extract the top-$k$ orthonormal eigenvectors (eigenfaces) $U_k$ via PCA / Singular Value Decomposition.
3. **Projection:** Map any aligned face into the $k$-dimensional face space: $w = U_k^T (x - \mu)$.
4. **Recognition:** Match against stored projections using minimum Euclidean distance $\|w - w_j\|_2$ within a calibrated threshold.
