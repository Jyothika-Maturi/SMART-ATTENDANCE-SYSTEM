# Smart Attendance System (Face Recognition)

A Flask web app that registers students via webcam and marks attendance
by recognizing their face, logging each entry to a daily CSV file.

## Features
- **Register** students by capturing a few face photos from a webcam.
- **Mark Attendance** by recognizing a live face against registered students.
- **Dashboard** to view attendance by date.
- **Student management** to view/remove registered students.
- Attendance stored as `attendance_records/attendance_<date>.csv`.
- Duplicate marking is prevented — one entry per student per day.

## Project Structure
```
smart-attendance-system/
├── app.py                  # Flask app + face recognition logic
├── requirements.txt
├── dataset/                 # saved face-sample images per student
├── encodings/encodings.pickle  # stored face encodings
├── attendance_records/      # daily CSV attendance logs
├── templates/                # HTML pages (Jinja2)
└── static/css/style.css      # styling
```

## Setup

1. **Python version**: use Python 3.9–3.11 (dlib wheels are easiest to install on these).

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   > `face_recognition` depends on `dlib`, which needs a C++ compiler to
   > build from source. If `pip install face_recognition` fails:
   > - **Windows**: install "Desktop development with C++" via the
   >   Visual Studio Build Tools, or install a pre-built dlib wheel
   >   matching your Python version (search "dlib whl <your-python-version>").
   > - **Mac**: `brew install cmake` first, then retry.
   > - **Linux**: `sudo apt install cmake build-essential` first, then retry.

3. **Run the app**:
   ```bash
   python app.py
   ```
   Open **http://127.0.0.1:5000** in your browser.

## How it works

1. **Register** (`/register`): enter a student name → a webcam window
   opens on the machine running the server → it captures 5 face samples
   automatically → each face is converted into a 128-number "encoding"
   (a numeric fingerprint) via `face_recognition.face_encodings()` →
   encodings are saved to `encodings/encodings.pickle`.

2. **Mark Attendance** (`/attendance`): opens the webcam → detects faces
   frame-by-frame → compares each detected face's encoding against all
   stored encodings using Euclidean distance
   (`face_recognition.face_distance`) → the closest match under the
   tolerance threshold (default `0.5`, tune in `app.py`) is marked present
   → written to today's CSV with a timestamp.

3. **Dashboard** (`/dashboard`): reads the CSV for a chosen date and
   displays it as a table.

## Notes & Limitations
- This app needs **local webcam access**, so it must run on your own
  machine (or a machine with a camera) — it will not work as-is in a
  cloud sandbox without a camera.
- OpenCV opens native windows (`cv2.imshow`) for the live camera feed
  during registration/recognition — these appear on the server's desktop,
  not inside the browser. For a fully browser-based camera (using the
  laptop's camera through the webpage itself), the capture logic would
  need to move to client-side JavaScript + a video-streaming endpoint —
  let me know if you'd like that version instead.
- Recognition accuracy depends on lighting and camera quality. Lower
  `FACE_MATCH_TOLERANCE` in `app.py` for stricter matching (fewer false
  positives), raise it if legitimate matches are being missed.
- For larger student counts (50+), consider switching the `model`
  parameter in `face_recognition.face_locations()` from `"hog"` (fast,
  CPU) to `"cnn"` (more accurate, needs a GPU for good speed).

## Possible Extensions
- Export attendance to Excel/PDF reports.
- Email/SMS parent notification on attendance.
- Multi-camera / classroom deployment.
- Admin login for register/dashboard pages.
