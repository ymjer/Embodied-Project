"""Tk dialog for LeRobot's interactive serial-port finder."""

from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk


class ArmPortFinder:
    def __init__(self, parent, arm, on_close):
        self.on_close = on_close
        self.aliases = {
            str(path.resolve()): str(path)
            for path in sorted(Path("/dev/serial/by-id").glob("*"))
        }
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-m", "lerobot.scripts.lerobot_find_port"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        self.lines = queue.SimpleQueue()
        self.port = None
        self.last_line = ""
        self.closed = False
        self.poll_timer = None
        self.window = tk.Toplevel(parent)
        self.window.title(f"Find port · {arm}")
        self.window.transient(parent)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.bind("<Escape>", lambda _: self.close())
        panel = ttk.Frame(self.window, padding=18)
        panel.pack(fill="both", expand=True)
        self.message = tk.StringVar(value="Reading available ports…")
        ttk.Label(panel, textvariable=self.message, wraplength=360, width=48).pack(
            fill="x", pady=(0, 12)
        )
        ttk.Button(panel, text="Cancel", command=self.close).pack(side="right")
        self.next = ttk.Button(panel, text="USB disconnected", command=self.disconnected,
                               state="disabled")
        self.next.pack(side="right", padx=(0, 8))
        self.window.grab_set()
        threading.Thread(target=self.read_output, daemon=True).start()
        self.poll()

    def read_output(self):
        with self.process.stdout as output:
            for line in output:
                self.lines.put(line.strip())
        self.process.wait()
        self.lines.put(None)

    def poll(self):
        self.poll_timer = None
        if self.closed:
            return
        while True:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                break
            if line is None:
                if self.process.returncode == 0 and self.port:
                    self.message.set(f"Found {self.port}. Reconnect the arm's USB cable.")
                    self.next.configure(text="Use detected port", state="normal",
                                        command=lambda: self.close(self.port))
                else:
                    self.message.set(self.last_line or "LeRobot could not identify the port.")
                    self.next.configure(state="disabled")
                return
            if line.startswith("Remove the USB cable"):
                self.message.set("Disconnect this arm's USB cable, then click USB disconnected.")
                self.next.configure(state="normal")
            match = re.fullmatch(r"The port of this MotorsBus is '([^']+)'", line)
            if match:
                device = match[1]
                self.port = self.aliases.get(device, device)
            if line:
                self.last_line = line
        self.poll_timer = self.window.after(50, self.poll)

    def disconnected(self):
        self.next.configure(state="disabled")
        self.message.set("Identifying the disconnected port…")
        try:
            self.process.stdin.write("\n")
            self.process.stdin.flush()
        except BrokenPipeError:
            pass  # The output reader reports the process failure.

    def close(self, port=None):
        if self.closed:
            return
        self.closed = True
        if self.poll_timer is not None:
            self.window.after_cancel(self.poll_timer)
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        self.window.destroy()
        self.on_close(port)
