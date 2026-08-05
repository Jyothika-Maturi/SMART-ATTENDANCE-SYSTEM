"""
Smart Attendance System using Face Recognition
------------------------------------------------
A Flask web app that:
  1. Registers students by capturing face images from a webcam and
     storing a face "encoding" (a numeric fingerprint of the face).
  2. Marks attendance by capturing a live frame, matching it against
     all known encodings, and logging a timestamped entry to CSV.
  3. Shows a dashboard of today's / all attendance records.

Run with:  python app.py
Then open: http://127.0.0.1:5000
"""

import os
import csv
import pickle
from datetime import datetime, date

import cv2
import numpy as np
import face_recognition
from flask import Flask, render_template, request, redirect, url_for, flash, Response, jsonify

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ENCODINGS_FILE = os.path.join(BASE_DIR, "encodings", "encodings.pickle")
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance_records")
FACE_MATCH_TOLERANCE = 0.5   # lower = stricter match
IMAGES_PER_STUDENT = 5       # how many photos to capture during registration

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(os.path.dirname(ENCODINGS_FILE), exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def load_encodings():
    """Load {name: [encoding, encoding, ...]} from disk."""
    if not os.path.exists(ENCODINGS_FILE):
        return {}
    with open(ENCODINGS_FILE, "rb") as f:
        return pickle.load(f)


def save_encodings(data):
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(data, f)


def todays_csv_path():
    filename = f"attendance_{date.today().isoformat()}.csv"
    return os.path.join(ATTENDANCE_DIR, filename)


def ensure_csv_header(path):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Date", "Time"])


def already_marked_today(name):
    path = todays_csv_path()
    if not os.path.exists(path):
        return False
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        return any(row["Name"] == name for row in reader)


def mark_attendance(name):
    if already_marked_today(name):
        return False
    path = todays_csv_path()
    ensure_csv_header(path)
    now = datetime.now()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])
    return True


def get_all_students():
    return sorted(load_encodings().keys())


def read_attendance(path):
    rows = []
    if os.path.exists(path):
        with open(path, "r", newline="") as f:
            rows = list(csv.DictReader(f))
    return rows


# --------------------------------------------------------------------------
# Camera capture generators
# --------------------------------------------------------------------------

def capture_face_encodings(student_name, num_images=IMAGES_PER_STUDENT):
    """Open webcam, detect a face, save crops + collect encodings."""
    cam = cv2.VideoCapture(0)
    collected = []
    count = 0
    student_dir = os.path.join(DATASET_DIR, student_name)
    os.makedirs(student_dir, exist_ok=True)

    while count < num_images:
        ret, frame = cam.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")

        if boxes:
            encodings = face_recognition.face_encodings(rgb, boxes)
            for enc, box in zip(encodings, boxes):
                collected.append(enc)
                top, right, bottom, left = box
                cv2.imwrite(os.path.join(student_dir, f"{student_name}_{count}.jpg"),
                            frame[top:bottom, left:right])
                count += 1
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                if count >= num_images:
                    break

        cv2.putText(frame, f"Captured {count}/{num_images}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Registering - press q to cancel", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()
    return collected


def recognize_from_webcam():
    """Open webcam, find best-matching known face, return the name (or None)."""
    known = load_encodings()
    if not known:
        return None, "No registered students yet."

    known_names, known_encs = [], []
    for name, enc_list in known.items():
        for enc in enc_list:
            known_names.append(name)
            known_encs.append(enc)

    cam = cv2.VideoCapture(0)
    recognized_name = None

    while True:
        ret, frame = cam.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        encodings = face_recognition.face_encodings(rgb, boxes)

        for enc, box in zip(encodings, boxes):
            distances = face_recognition.face_distance(known_encs, enc)
            best_idx = np.argmin(distances) if len(distances) else None
            name = "Unknown"
            if best_idx is not None and distances[best_idx] <= FACE_MATCH_TOLERANCE:
                name = known_names[best_idx]

            top, right, bottom, left = box
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.putText(frame, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            if name != "Unknown":
                recognized_name = name

        cv2.imshow("Attendance - press q to stop", frame)
        if recognized_name or (cv2.waitKey(1) & 0xFF == ord("q")):
            cv2.waitKey(800)  # brief pause so the box/name is visible
            break

    cam.release()
    cv2.destroyAllWindows()

    if recognized_name:
        return recognized_name, None
    return None, "No matching face found."


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html", student_count=len(get_all_students()))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        if not name:
            flash("Please enter a student name.", "error")
            return redirect(url_for("register"))

        data = load_encodings()
        if name in data:
            flash(f"'{name}' is already registered.", "error")
            return redirect(url_for("register"))

        flash("Look at the webcam window that just opened. Capturing photos...", "info")
        new_encodings = capture_face_encodings(name)

        if not new_encodings:
            flash("No face detected. Please try again with better lighting.", "error")
            return redirect(url_for("register"))

        data[name] = new_encodings
        save_encodings(data)
        flash(f"'{name}' registered successfully with {len(new_encodings)} face samples.", "success")
        return redirect(url_for("index"))

    return render_template("register.html")


@app.route("/attendance", methods=["GET", "POST"])
def attendance():
    if request.method == "POST":
        name, error = recognize_from_webcam()
        if error:
            flash(error, "error")
        elif name:
            marked = mark_attendance(name)
            if marked:
                flash(f"Attendance marked for {name}.", "success")
            else:
                flash(f"{name} was already marked present today.", "info")
        return redirect(url_for("attendance"))

    return render_template("attendance.html")


@app.route("/dashboard")
def dashboard():
    selected_date = request.args.get("date", date.today().isoformat())
    path = os.path.join(ATTENDANCE_DIR, f"attendance_{selected_date}.csv")
    records = read_attendance(path)

    # list available dates for the dropdown
    available_dates = sorted(
        {f.replace("attendance_", "").replace(".csv", "")
         for f in os.listdir(ATTENDANCE_DIR) if f.endswith(".csv")},
        reverse=True
    )

    return render_template(
        "dashboard.html",
        records=records,
        selected_date=selected_date,
        available_dates=available_dates,
        students=get_all_students(),
    )


@app.route("/students")
def students():
    return render_template("students.html", students=get_all_students())


@app.route("/api/delete_student/<name>", methods=["POST"])
def delete_student(name):
    data = load_encodings()
    if name in data:
        del data[name]
        save_encodings(data)
        flash(f"Removed '{name}' from registered students.", "success")
    return redirect(url_for("students"))


if __name__ == "__main__":
    app.run(debug=True)
