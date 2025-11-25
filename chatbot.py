import tkinter as tk
from tkinter import Scrollbar
import subprocess
import threading
import os
import re

# =================== CONFIG ===================
OLLAMA_PATH = r"C:\Users\L E N O V O\AppData\Local\Programs\Ollama\ollama.exe"
MODEL_NAME = "tinyllama"

# =================== CLEAN OUTPUT ===================
def clean_output(text):
    text = re.sub(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])', '', text)
    text = ''.join(ch for ch in text if ch.isprintable() or ch.isspace())
    return text.strip()

# =================== OLLAMA STREAM ===================
def get_ollama_response_stream(prompt, callback):
    if not os.path.exists(OLLAMA_PATH):
        callback("❌ Ollama executable not found.")
        return

    try:
        process = subprocess.Popen(
            [OLLAMA_PATH, "run", MODEL_NAME],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="ignore"
        )

        process.stdin.write(prompt + "\n")
        process.stdin.close()

        for line in process.stdout:
            line = clean_output(line)
            if line:
                callback(line)

    except Exception as e:
        callback("❌ Exception: " + str(e))


# =================== GUI ===================
root = tk.Tk()
root.title("🌟 AmritaAssist 🌟")
root.geometry("700x600")
root.resizable(False, False)
root.configure(bg="#f7d9c4")  # Sunset background


# ------------------- Header -------------------
header = tk.Label(
    root,
    text="🤖 Amrita AI Assistant",
    bg="#d98961",
    fg="white",
    font=("Segoe UI", 17, "bold"),
    pady=12
)
header.pack(fill=tk.X)


# ------------------- Chat Canvas -------------------
chat_canvas = tk.Canvas(root, bg="#f7d9c4", highlightthickness=0, bd=0)
scrollbar = Scrollbar(root, orient="vertical", command=chat_canvas.yview)
chat_canvas.configure(yscrollcommand=scrollbar.set)

scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
chat_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

bubble_frame = tk.Frame(chat_canvas, bg="#f7d9c4")
canvas_window = chat_canvas.create_window((0, 0), window=bubble_frame, anchor="nw")

def update_scroll(event=None):
    chat_canvas.configure(scrollregion=chat_canvas.bbox("all"))
    chat_canvas.yview_moveto(1.0)

bubble_frame.bind("<Configure>", update_scroll)

# FIX: Make inner frame width match canvas width
def resize_inner_frame(event):
    chat_canvas.itemconfig(canvas_window, width=event.width)

chat_canvas.bind("<Configure>", resize_inner_frame)


# =================== ADD CHAT BUBBLE ===================
def add_bubble(message, sender):
    if not message.strip():
        return

    if sender == "user":
        bgc = "#ff8c66"      # coral
        anchor_side = "e"
    else:
        bgc = "#b07a5a"      # warm brown
        anchor_side = "w"

    bubble = tk.Label(
        bubble_frame,
        text=message,
        bg=bgc,
        fg="white",
        font=("Segoe UI", 12),
        wraplength=350,
        justify="left",
        padx=14,
        pady=10
    )

    bubble.pack(anchor=anchor_side, pady=6, padx=12)


# =================== SEND MESSAGE ===================
def send_message(event=None):
    user_input = entry.get().strip()
    if not user_input:
        return

    add_bubble(user_input, "user")
    entry.delete(0, tk.END)

    # Typing indicator
    typing_label = tk.Label(
        bubble_frame,
        text="Bot is typing...",
        bg="#f7d9c4",
        fg="#6d4c41",
        font=("Segoe UI", 11, "italic")
    )
    typing_label.pack(anchor="w", pady=2, padx=15)
    update_scroll()

    def run_bot():
        for msg in get_stream(user_input):
            root.after(0, lambda m=msg: add_bubble(m, "bot"))

        typing_label.destroy()

    threading.Thread(target=run_bot, daemon=True).start()


def get_stream(prompt):
    messages = []
    try:
        process = subprocess.Popen(
            [OLLAMA_PATH, "run", MODEL_NAME],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        process.stdin.write(prompt + "\n")
        process.stdin.close()

        for line in process.stdout:
            cleaned = clean_output(line)
            if cleaned:
                yield cleaned

    except:
        yield "⚠️ Error communicating with AI."


# ------------------- Entry Area -------------------
entry_frame = tk.Frame(root, bg="#f7d9c4")
entry_frame.pack(fill=tk.X, pady=10)

entry = tk.Entry(
    entry_frame,
    font=("Segoe UI", 14),
    bg="white",
    fg="black",
    bd=2,
    relief="flat"
)
entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10, ipady=8)

send_btn = tk.Button(
    entry_frame,
    text="Send ➤",
    command=send_message,
    bg="#d98961",
    fg="white",
    font=("Segoe UI", 12, "bold"),
    bd=0,
    padx=18,
    pady=6
)
send_btn.pack(side=tk.RIGHT, padx=10)

entry.bind("<Return>", send_message)

root.mainloop()
