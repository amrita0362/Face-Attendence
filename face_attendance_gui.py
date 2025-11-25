import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
import cv2
import os
import json
import numpy as np
from datetime import datetime
import csv
from pathlib import Path
import time

# ---------- Config ----------
HAAR_FILE = "haarcascade_frontalface_default.xml"
DATASET_DIR = Path("dataset")
USERS_FILE = Path("users.json")
TRAINER_FILE = Path("trainer.yml")
ATTENDANCE_CSV = Path("attendance.csv")
ATTENDANCE_JSON = Path("attendance.json")
SAMPLES_PER_USER = 40
CAMERA_ID = 0
CONFIDENCE_THRESHOLD = 70.0
IMG_SIZE = (200, 200)
DATASET_DIR.mkdir(exist_ok=True)

# Check cascade file
if not Path(HAAR_FILE).exists():
    raise FileNotFoundError(f"'{HAAR_FILE}' not found in script folder.")
face_cascade = cv2.CascadeClassifier(HAAR_FILE)

# ---------- Persistence ----------
def load_users():
    if USERS_FILE.exists():
        try:
            return json.load(open(USERS_FILE, "r", encoding="utf-8"))
        except:
            return {}
    return {}


def save_users(users):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2, ensure_ascii=False)


def append_attendance(entry):
    # Write to CSV
    header = ["ID", "Name", "Date", "Time", "Status"]
    file_exists = ATTENDANCE_CSV.exists()
    with open(ATTENDANCE_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow([entry["id"], entry["name"], entry["date"], entry["time"], entry.get("status", "Present")])
    # Write to JSON
    data = []
    if ATTENDANCE_JSON.exists():
        try:
            data = json.load(open(ATTENDANCE_JSON, "r", encoding="utf-8"))
        except:
            data = []
    data.append(entry)
    with open(ATTENDANCE_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

# ---------- Training ----------
def train_model(parent):
    """Train LBPH recognizer from images in DATASET_DIR. Returns True if trained."""
    faces, ids = [], []
    for user_dir in DATASET_DIR.iterdir():
        if not user_dir.is_dir():
            continue
        try:
            label = int(user_dir.name)
        except:
            continue
        for imgf in user_dir.iterdir():
            if imgf.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue
            img = cv2.imread(str(imgf), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(cv2.resize(img, IMG_SIZE))
                ids.append(label)
    if not faces:
        # No images to train on
        return False
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
    except AttributeError:
        messagebox.showerror("Training Error", "LBPH recognizer not found. Install 'opencv-contrib-python'.", parent=parent)
        return False
    recognizer.train(faces, np.array(ids))
    recognizer.write(str(TRAINER_FILE))
    return True


def get_last_trained_display():
    if not TRAINER_FILE.exists():
        return "Never"
    try:
        mtime = TRAINER_FILE.stat().st_mtime
        return datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
    except:
        return "Unknown"

# ---------- Registration ----------
def register_user_popup(parent):
    id_str = simpledialog.askstring("Register - ID", "Enter numeric ID:", parent=parent)
    if not id_str or not id_str.strip().isdigit():
        return
    user_id = id_str.strip()
    name = simpledialog.askstring("Register - Name", "Enter user name:", parent=parent)
    if not name or not name.strip():
        return
    name = name.strip()
    user_dir = DATASET_DIR / user_id
    user_dir.mkdir(exist_ok=True)
    cam = cv2.VideoCapture(CAMERA_ID)
    if not cam.isOpened():
        messagebox.showerror("Register Error", "Cannot open camera.", parent=parent)
        return
    sample_count = 0
    messagebox.showinfo("Register", f"Capturing for {name}. Press 'q' to stop early.", parent=parent)
    while True:
        ret, frame = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for (x, y, w, h) in face_cascade.detectMultiScale(gray, 1.1, 5):
            if sample_count >= SAMPLES_PER_USER:
                break
            sample_count += 1
            face_img = cv2.resize(gray[y:y+h, x:x+w], IMG_SIZE)
            cv2.imwrite(str(user_dir / f"{user_id}_{sample_count}.jpg"), face_img)
            # Draw guide rectangle and counter with aqua color
            cv2.rectangle(frame, (x, y), (x + w, y + h), (21, 160, 224), 2)
            cv2.putText(frame, f"{sample_count}/{SAMPLES_PER_USER}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (21, 160, 224), 2)
        cv2.imshow(f"Registering - {name} (q=quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q') or sample_count >= SAMPLES_PER_USER:
            break
    cam.release()
    cv2.destroyAllWindows()
    users = load_users()
    users[user_id] = name
    save_users(users)
    messagebox.showinfo("Register", f"Registration completed for {name}. Collected {sample_count} samples.", parent=parent)

    # Auto-train silently (no info box); show a short info only if training succeeded.
    trained = train_model(parent)
    if trained:
        # small non-blocking info (use showinfo so user knows training happened)
        messagebox.showinfo("Auto-Train", "Model automatically trained after registration.", parent=parent)

# ---------- Recognition ----------
def recognition_popup(parent, only_first_per_day=True):
    if not TRAINER_FILE.exists():
        messagebox.showwarning("Recognition", "Trainer not found. Register a user to auto-train first.", parent=parent)
        return
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(str(TRAINER_FILE))
    except Exception as e:
        messagebox.showerror("Recognition Error", f"Failed to load model: {e}", parent=parent)
        return
    users = load_users()
    today_logged = set()
    if only_first_per_day and ATTENDANCE_CSV.exists():
        today = datetime.now().strftime("%Y-%m-%d")
        try:
            with open(ATTENDANCE_CSV, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("Date") == today:
                        today_logged.add(r.get("ID"))
        except:
            today_logged = set()
    cam = cv2.VideoCapture(CAMERA_ID)
    if not cam.isOpened():
        messagebox.showerror("Recognition", "Cannot open camera.", parent=parent)
        return
    messagebox.showinfo("Recognition", "Recognition started. Press 'q' to stop.", parent=parent)
    while True:
        ret, frame = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for (x, y, w, h) in face_cascade.detectMultiScale(gray, 1.1, 5):
            face = cv2.resize(gray[y:y+h, x:x+w], IMG_SIZE)
            try:
                label, conf = recognizer.predict(face)
            except:
                label, conf = -1, 999
            if conf <= CONFIDENCE_THRESHOLD:
                user_id = str(label)
                user_name = users.get(user_id, "Unknown")
                cv2.rectangle(frame, (x, y), (x + w, y + h), (21, 160, 224), 2)
                cv2.putText(frame, f"{user_name} ({conf:.1f})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (21, 160, 224), 2)
                now = datetime.now()
                entry = {"id": user_id, "name": user_name, "date": now.strftime("%Y-%m-%d"), "time": now.strftime("%H:%M:%S"), "status": "Present"}
                if not only_first_per_day or user_id not in today_logged:
                    append_attendance(entry)
                    today_logged.add(user_id)
            else:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (180, 180, 180), 2)
                cv2.putText(frame, f"Unknown ({conf:.1f})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)
        cv2.imshow("Recognition - q=quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cam.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Recognition", "Recognition stopped.", parent=parent)

# ---------- Attendance Viewer ----------
class AttendanceViewer(ttk.Frame):
    def __init__(self, parent, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        self.setup_widgets()

    def setup_widgets(self):
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", pady=(6, 10))
        ttk.Button(toolbar, text="Refresh", command=self.load_attendance).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Export CSV...", command=self.export_csv).pack(side="left", padx=6)
        ttk.Button(toolbar, text="Clear Logs", command=self.clear_logs).pack(side="left", padx=6)
        # Treeview with new columns: ID | Name | Status | Date | Time
        columns = ("ID", "Name", "Status", "Date", "Time")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=15)
        for c in columns:
            self.tree.heading(c, text=c)
            # center small columns
            anchor = "center" if c in ("ID", "Status", "Date", "Time") else "w"
            self.tree.column(c, anchor=anchor, width=120 if c!="Name" else 260)
        self.tree.pack(fill="both", expand=True, padx=6, pady=6)
        self.load_attendance()

    def load_attendance(self):
        for r in self.tree.get_children():
            self.tree.delete(r)
        if ATTENDANCE_CSV.exists():
            try:
                with open(ATTENDANCE_CSV, "r", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        self.tree.insert("", "end", values=(r.get("ID"), r.get("Name"), r.get("Status"), r.get("Date"), r.get("Time")))
            except Exception as e:
                messagebox.showerror("Attendance Viewer", f"Failed to load: {e}")
        else:
            # no file yet - empty table
            pass

    def export_csv(self):
        if not ATTENDANCE_CSV.exists():
            messagebox.showinfo("Export CSV", "No attendance records to export.")
            return
        dest = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if dest:
            try:
                open(dest, "wb").write(open(ATTENDANCE_CSV, "rb").read())
                messagebox.showinfo("Export CSV", f"Exported to {dest}")
            except Exception as e:
                messagebox.showerror("Export CSV", f"Failed: {e}")

    def clear_logs(self):
        if messagebox.askyesno("Clear Logs", "This will delete attendance CSV and JSON. Continue?"):
            try:
                if ATTENDANCE_CSV.exists():
                    ATTENDANCE_CSV.unlink()
                if ATTENDANCE_JSON.exists():
                    ATTENDANCE_JSON.unlink()
                self.load_attendance()
                messagebox.showinfo("Clear Logs", "Logs cleared.")
            except Exception as e:
                messagebox.showerror("Clear Logs", f"Failed: {e}")

# ---------- Main Application UI (Aqua White Professional) ----------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Attendance — Aqua White")
        self.geometry("1000x640")
        self.resizable(False, False)

        # Colors
        self.bg = "#f6fbff"          # page background
        self.sidebar_bg = "#e6f6fb"  # sidebar panel
        self.header_aqua = "#99ddf6" # header accent
        self.primary = "#0b79b5"     # main blue
        self.soft = "#dff3fb"        # soft card bg
        self.card_bg = "#ffffff"

        self.style = ttk.Style(self)
        self.setup_style()
        self.create_layout()

    def setup_style(self):
        self.configure(bg=self.bg)
        # Try to use default theme; fallback to clam
        try:
            self.style.theme_use("default")
        except:
            self.style.theme_use("clam")
        # Frame styles
        self.style.configure("Sidebar.TFrame", background=self.sidebar_bg)
        self.style.configure("Header.TFrame", background=self.header_aqua)
        self.style.configure("Card.TFrame", background=self.card_bg, relief="flat")
        self.style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"), background=self.bg, foreground=self.primary)
        self.style.configure("Small.TLabel", font=("Segoe UI", 10), background=self.bg)
        self.style.configure("SidebarTitle.TLabel", font=("Segoe UI", 14, "bold"), background=self.sidebar_bg, foreground=self.primary)
        self.style.configure("TButton", font=("Segoe UI", 10), padding=6)
        self.style.map("TButton", background=[("active", self.header_aqua)])

        # Treeview
        self.style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        self.style.configure("Treeview", rowheight=22, font=("Segoe UI", 10))

    def create_layout(self):
        # Left sidebar
        sidebar = ttk.Frame(self, width=240, style="Sidebar.TFrame")
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        # Sidebar header
        sbh = ttk.Frame(sidebar, style="Sidebar.TFrame")
        sbh.pack(fill="x", pady=18)
        ttk.Label(sbh, text="Aqua Attendance", style="SidebarTitle.TLabel").pack(padx=16)
        ttk.Label(sbh, text="Employee Face Log", font=("Segoe UI", 9), background=self.sidebar_bg).pack(padx=16, pady=(2, 12))

        # Sidebar buttons (no train)
        btn_defs = [
            ("🏠  Dashboard", self.show_dashboard),
            ("➕  Register", self.show_register),
            ("📸  Take Attendance", self.start_recognition_confirm),
            ("📋  Attendance Records", self.show_viewer),
            ("⎋  Exit", self.on_exit),
        ]
        for text, cmd in btn_defs:
            b = ttk.Button(sidebar, text=text, command=cmd)
            b.pack(fill="x", padx=16, pady=8)

        # Main right content
        self.content = ttk.Frame(self, style="Card.TFrame")
        self.content.pack(side="left", fill="both", expand=True, padx=18, pady=18)

        # Build pages
        self.pages = {}
        self.pages["dashboard"] = self.make_dashboard(self.content)
        self.pages["register"] = self.make_register(self.content)
        self.pages["viewer"] = AttendanceViewer(self.content)

        # Show default page
        self.show_page("dashboard")

    # Page switching
    def show_page(self, name):
        for p in self.pages.values():
            p.pack_forget()
        page = self.pages.get(name)
        if page:
            page.pack(fill="both", expand=True)

    # Added methods referenced by the UI buttons
    def show_register(self):
        self.show_page("register")

    def show_viewer(self):
        # ensure data is fresh then show
        try:
            self.pages["viewer"].load_attendance()
        except Exception:
            pass
        self.show_page("viewer")

    # Confirm wrapper for starting recognition
    def start_recognition_confirm(self):
        if messagebox.askyesno("Start Recognition", "Start face recognition for attendance?"):
            recognition_popup(self)

    def on_exit(self):
        if messagebox.askokcancel("Exit", "Do you really want to exit?"):
            self.destroy()

    # ---------------- Pages ----------------
    def make_dashboard(self, parent):
        frm = ttk.Frame(parent)
        # Header
        header = ttk.Frame(frm, style="Header.TFrame")
        header.pack(fill="x", pady=(0, 12))
        header.pack_propagate(False)
        header.configure(height=68)
        ttk.Label(header, text="Dashboard", font=("Segoe UI", 16, "bold"), background=self.header_aqua, foreground="#024a6a").pack(side="left", padx=18, pady=18)
        # Cards frame
        cards = ttk.Frame(frm)
        cards.pack(fill="x", pady=(6, 14))

        # Stats
        users = load_users()
        num_users = len(users)
        attendance_count = 0
        if ATTENDANCE_CSV.exists():
            try:
                with open(ATTENDANCE_CSV, "r", encoding="utf-8") as f:
                    attendance_count = max(0, sum(1 for _ in f) - 1)
            except:
                attendance_count = 0
        model_status = "Trained" if TRAINER_FILE.exists() else "Not Trained"
        last_trained = get_last_trained_display()

        stats = [
            ("Registered Users", str(num_users)),
            ("Attendance Records", str(attendance_count)),
            ("Model Status", model_status),
            ("Last Trained", last_trained)
        ]

        # A nice card look
        for idx, (label_text, val) in enumerate(stats):
            card = ttk.Frame(cards, style="Card.TFrame")
            card.pack(side="left", padx=10, ipadx=12, ipady=10, pady=6)
            ttk.Label(card, text=label_text, font=("Segoe UI", 10, "bold"), background=self.card_bg).pack(anchor="w", padx=10, pady=(6,2))
            ttk.Label(card, text=val, font=("Segoe UI", 18 if idx < 2 else 10), background=self.card_bg, foreground=self.primary).pack(anchor="w", padx=10, pady=(2,10))

        # Action buttons
        actions = ttk.Frame(frm)
        actions.pack(fill="x", pady=(6, 8))
        ttk.Button(actions, text="Register New User", command=lambda: register_user_popup(self)).pack(side="left", padx=8)
        ttk.Button(actions, text="Take Attendance (Camera)", command=lambda: recognition_popup(self)).pack(side="left", padx=8)
        ttk.Button(actions, text="Open Attendance Records", command=lambda: [self.pages["viewer"].load_attendance(), self.show_page("viewer")]).pack(side="left", padx=8)

        # Quick users list on dashboard
        users_frame = ttk.Frame(frm)
        users_frame.pack(fill="both", expand=True, pady=(12, 0))
        ttk.Label(users_frame, text="Registered Users (preview)", font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=6, pady=(2,6))
        listbox = tk.Listbox(users_frame, height=8)
        listbox.pack(fill="both", padx=6, pady=6)
        for uid, name in users.items():
            listbox.insert("end", f"{uid} — {name}")

        return frm

    def make_register(self, parent):
        frm = ttk.Frame(parent)
        ttk.Label(frm, text="Register New User", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(frm, text="Use camera to capture face samples. Press 'q' in the camera window to stop early.", font=("Segoe UI", 10)).pack(anchor="w", pady=(6,12))
        ttk.Button(frm, text="Register (Open Camera)", command=lambda: register_user_popup(self)).pack(anchor="w", padx=6, pady=6)

        # Existing users list
        box = ttk.Frame(frm)
        box.pack(fill="both", expand=True, padx=6, pady=12)
        ttk.Label(box, text="Existing Users:", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        listbox = tk.Listbox(box, height=12)
        listbox.pack(fill="both", expand=True, pady=6)

        def refresh_list():
            listbox.delete(0, "end")
            for uid, name in load_users().items():
                listbox.insert("end", f"{uid} — {name}")

        ttk.Button(box, text="Refresh", command=refresh_list).pack(anchor="e", pady=6)
        refresh_list()
        return frm

    def show_dashboard(self):
        # rebuild dashboard to refresh stats
        try:
            self.pages["dashboard"].destroy()
        except Exception:
            pass
        self.pages["dashboard"] = self.make_dashboard(self.content)
        self.show_page("dashboard")

# Run the app
if __name__ == "__main__":
    app = App()
    app.mainloop()
