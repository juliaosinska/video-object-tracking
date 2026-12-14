# GENAI: Claude – the whole GUI: live playback of the processing (tracking, detections, masks, original and gray),
#                 parameters, saving of the result images and of the processed video, comparison of parameter sets
#
# The GUI only calls the analysis functions and shows the results:
#   video.py                  - load_video, get_video_info, resize_frame
#   background_subtraction.py - create_background_model, get_motion_mask
#   detection.py              - clean_mask, detect_objects
#   tracker.py                - CentroidTracker
#   drawing.py                - draw_detections, draw_tracks

import os
import time
import traceback
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from video import VIDEO_PATH, load_video, get_video_info, resize_frame
from background_subtraction import create_background_model, get_motion_mask
from detection import clean_mask, detect_objects
from tracker import CentroidTracker
from drawing import draw_detections, draw_tracks

VIEW_TRACKING = "Tracking (ids and trajectories)"
VIEW_DETECTIONS = "Detections (boxes and centroids)"
VIEW_MASKS = "Masks: before / after morphology"
VIEW_ORIGINAL = "Original: color / grayscale"
VIEW_ALL = "All four steps"
VIEWS = [VIEW_TRACKING, VIEW_DETECTIONS, VIEW_MASKS, VIEW_ORIGINAL, VIEW_ALL]

# key, label, default, from, to, step
PARAMETERS = [
    ("width", "Frame width", 960, 160, 3840, 80),
    ("var_threshold", "MOG2 varThreshold", 40, 1, 500, 1),
    ("open_size", "Opening", 3, 1, 51, 1),
    ("close_size", "Closing", 9, 1, 51, 1),
    ("min_area", "Min area", 300, 1, 100000, 50),
    ("max_distance", "Max distance", 50, 1, 1000, 5),
    ("max_disappeared", "Max disappeared", 10, 0, 300, 1),
    ("max_trail", "Trail length", 30, 2, 1000, 5),
    ("skip", "Skip first frames", 30, 0, 10000, 5),
]

# parameter sets of the comparison: changes relative to the parameters chosen in the window
COMPARISON = [
    ("chosen parameters", {}),
    ("detectShadows=False, varThreshold=16 (task)", {"shadows": False, "var_threshold": 16}),
    ("no morphology (1 / 1)", {"open_size": 1, "close_size": 1}),
    ("closing 25", {"close_size": 25}),
    ("min area 1000", {"min_area": 1000}),
    ("max distance 20", {"max_distance": 20}),
    ("max disappeared 0", {"max_disappeared": 0}),
    ("max disappeared 30", {"max_disappeared": 30}),
]


class Processor:
    """One run over the video: keeps the model and the tracker, processes one frame per step() call."""

    def __init__(self, path, params):
        self.params = params
        self.video = load_video(path)
        if self.video is None:
            raise ValueError(f"Could not open the video: {path}")
        self.fps, self.total, _, _ = get_video_info(self.video)
        self.fps = self.fps if self.fps and self.fps > 0 else 25.0
        self.model = create_background_model(params["var_threshold"], params["shadows"])
        self.tracker = CentroidTracker(params["max_distance"], params["max_disappeared"], params["max_trail"])
        self.index = -1                    # number of the last processed frame (from 0)
        self.frame = self.mask = self.cleaned = None
        self.detections, self.objects = [], {}
        self.counts = []                   # detections per analysed frame
        self.largest = []                  # largest box per analysed frame (share of the image)
        self.life = {}                     # id -> number of frames in which the object was detected

    def step(self):
        ok, frame = self.video.read()
        if not ok:
            return False
        self.index += 1
        p = self.params
        self.frame = resize_frame(frame, p["width"])
        # the model sees every frame, also the skipped ones - it has to learn the background
        self.mask = get_motion_mask(self.model, self.frame)
        self.cleaned = clean_mask(self.mask, p["open_size"], p["close_size"])
        if self.index >= p["skip"]:
            self.detections = detect_objects(self.cleaned, p["min_area"])
            self.objects = self.tracker.update(self.detections)
            self.counts.append(len(self.detections))
            boxes = [d["bounding_box"] for d in self.detections]
            self.largest.append(max([w * h for _, _, w, h in boxes], default=0) / self.mask.size)
            for object_id, obj in self.objects.items():
                if obj["disappeared"] == 0:
                    self.life[object_id] = self.life.get(object_id, 0) + 1
        return True

    def statistics(self):
        life = list(self.life.values())
        return {"objects": float(np.mean(self.counts)) if self.counts else 0.0, "ids": len(life),
                "long": sum(n >= self.fps for n in life), "median": float(np.median(life)) if life else 0.0,
                "largest": 100 * float(np.mean(self.largest)) if self.largest else 0.0}

    def close(self):
        self.video.release()


class TrackingGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Motion Detection and Tracking")
        self.root.geometry("1400x950")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.results = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
        self.processor = None
        self.state = "stopped"            # stopped / running / paused / comparing
        self.writer = None
        self.job = None                   # identifier of the scheduled step (root.after)
        self.comparison_queue = []
        self.photo = None                 # reference, otherwise Tkinter drops the image
        self.shown = None                 # last shown image (BGR), redrawn when the window is resized

        # --- 1. Control panel ---
        top = tk.LabelFrame(root, text="Control Panel", padx=8, pady=6)
        top.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(10, 4))
        self.path_var = tk.StringVar(value=VIDEO_PATH)
        tk.Button(top, text="Video...", command=self.choose_video).pack(side=tk.LEFT)
        self.path_label = tk.Label(top, text=os.path.basename(VIDEO_PATH), fg="#555")
        self.path_label.pack(side=tk.LEFT, padx=(5, 15))
        tk.Button(top, text="Start", width=8, bg="#e0e0e0", command=self.start).pack(side=tk.LEFT, padx=2)
        self.pause_button = tk.Button(top, text="Pause", width=8, command=self.toggle_pause)
        self.pause_button.pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="Next frame", command=self.next_frame).pack(side=tk.LEFT, padx=2)
        tk.Button(top, text="Stop", width=8, command=self.stop).pack(side=tk.LEFT, padx=2)
        tk.Label(top, text="View:").pack(side=tk.LEFT, padx=(15, 2))
        self.view_var = tk.StringVar(value=VIEW_TRACKING)
        box = ttk.Combobox(top, textvariable=self.view_var, values=VIEWS, state="readonly", width=32)
        box.pack(side=tk.LEFT)
        box.bind("<<ComboboxSelected>>", lambda event: self.show_frame())
        self.fast_var = tk.BooleanVar(value=False)
        tk.Checkbutton(top, text="As fast as possible", variable=self.fast_var).pack(side=tk.LEFT, padx=10)

        # --- 2. Parameters ---
        params = tk.LabelFrame(root, text="Parameters (used from the next Start)", padx=8, pady=4)
        params.pack(side=tk.TOP, fill=tk.X, padx=10, pady=4)
        self.param_vars = {}
        for key, label, default, low, high, step in PARAMETERS:
            cell = tk.Frame(params)
            cell.pack(side=tk.LEFT, padx=5)
            tk.Label(cell, text=label).pack()
            self.param_vars[key] = tk.StringVar(value=str(default))
            tk.Spinbox(cell, from_=low, to=high, increment=step, textvariable=self.param_vars[key], width=8).pack()
        self.shadows_var = tk.BooleanVar(value=True)
        tk.Checkbutton(params, text="detectShadows", variable=self.shadows_var).pack(side=tk.LEFT, padx=10)

        # --- 3. Saving and comparison ---
        save = tk.LabelFrame(root, text="Results", padx=8, pady=4)
        save.pack(side=tk.TOP, fill=tk.X, padx=10, pady=4)
        tk.Button(save, text="Save images of this frame", command=self.save_images).pack(side=tk.LEFT, padx=2)
        tk.Label(save, text="Save images automatically at frame (empty = off):").pack(side=tk.LEFT, padx=(15, 2))
        self.auto_var = tk.StringVar(value="")
        tk.Entry(save, textvariable=self.auto_var, width=6).pack(side=tk.LEFT)
        self.record_var = tk.BooleanVar(value=False)
        tk.Checkbutton(save, text="Save the processed video (from the next Start)",
                       variable=self.record_var).pack(side=tk.LEFT, padx=15)
        tk.Button(save, text="Compare parameters", command=self.start_comparison).pack(side=tk.LEFT, padx=10)

        # --- 4. Status bar (before the image, so it is never pushed out of the window) ---
        self.status_var = tk.StringVar(value="Click Start.")
        tk.Label(root, textvariable=self.status_var, bd=1, relief=tk.SUNKEN, anchor=tk.W, padx=5,
                 pady=3).pack(side=tk.BOTTOM, fill=tk.X)

        # --- 5. Image and the comparison table (the table is shown only after a comparison) ---
        self.table_frame = tk.LabelFrame(root, text="Comparison of parameters (whole video)")
        columns = [("name", "parameter set", 330), ("objects", "objects / frame", 110), ("ids", "ids", 70),
                   ("long", "ids seen >= 1 s", 110), ("median", "median id life [frames]", 150),
                   ("largest", "largest box, mean [% of frame]", 190)]
        self.table = ttk.Treeview(self.table_frame, columns=[c[0] for c in columns], show="headings",
                                  height=len(COMPARISON))
        for key, label, width in columns:
            self.table.heading(key, text=label)
            self.table.column(key, width=width, anchor=tk.W if key == "name" else tk.CENTER, stretch=True)
        self.table.pack(fill=tk.X)
        self.canvas = tk.Canvas(root, bg="#222", highlightthickness=0)
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=4)
        self.canvas.bind("<Configure>", lambda event: self.redraw())

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    def choose_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
                                          initialdir=os.path.dirname(self.path_var.get()))
        if path:
            self.stop()
            self.path_var.set(path)
            self.path_label.config(text=os.path.basename(path))

    def read_params(self):
        values = {"shadows": self.shadows_var.get()}
        for key, label, _, low, high, _ in PARAMETERS:
            try:
                value = int(self.param_vars[key].get())
            except ValueError:
                raise ValueError(f"{label} must be a whole number.") from None
            if not low <= value <= high:
                raise ValueError(f"{label} must be between {low} and {high}.")
            values[key] = value
        return values

    def read_auto_frame(self):
        text = self.auto_var.get().strip()
        return int(text) if text.isdigit() else None

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------
    def start(self):
        self.stop()
        try:
            self.processor = Processor(self.path_var.get(), self.read_params())
        except ValueError as e:
            self.status_var.set(str(e))
            return
        self.table_frame.pack_forget()
        self.state = "running"
        self.pause_button.config(text="Pause")
        self.tick()

    def toggle_pause(self):
        if self.state == "running":
            self.state = "paused"
            self.cancel_job()
            self.pause_button.config(text="Resume")
            self.update_status()
        elif self.state == "paused":
            self.state = "running"
            self.pause_button.config(text="Pause")
            self.tick()

    def next_frame(self):
        """One frame forward while paused."""
        if self.state == "running":
            self.toggle_pause()
        elif self.state == "paused":
            self.process_one()

    def stop(self):
        self.cancel_job()
        self.comparison_queue = []
        self.release_writer()
        if self.processor is not None:
            self.processor.close()
        if self.state != "stopped":
            self.status_var.set("Stopped.")
        self.state = "stopped"
        self.pause_button.config(text="Pause")

    def cancel_job(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None

    def tick(self):
        self.job = None
        started = time.perf_counter()
        if not self.process_one() or self.state != "running":
            return
        delay = 1
        if not self.fast_var.get():
            delay = max(1, int(1000 * (1 / self.processor.fps - (time.perf_counter() - started))))
        self.job = self.root.after(delay, self.tick)

    def process_one(self):
        try:
            if not self.processor.step():
                self.finish()
                return False
            self.write_video()
            self.show_frame()
            if self.processor.index == self.read_auto_frame():
                self.save_images()
            return True
        except Exception as e:
            traceback.print_exc()
            self.stop()
            self.status_var.set(f"Error {type(e).__name__}: {e} (traceback in the console)")
            return False

    def finish(self):
        recorded = self.writer is not None
        s = self.processor.statistics()
        frames = self.processor.index + 1
        self.stop()
        self.status_var.set(f"End of the video: {frames} frames, {s['ids']} ids, {s['objects']:.1f} objects per frame, "
                            f"{s['long']} ids seen for at least 1 s" + (", video saved to results/tracking.mp4" if recorded else ""))

    # ------------------------------------------------------------------
    # Showing the frame
    # ------------------------------------------------------------------
    def tracking_image(self):
        return draw_tracks(self.processor.frame, self.processor.objects)

    def detection_image(self):
        return draw_detections(self.processor.frame, self.processor.detections)

    def current_image(self):
        p, view = self.processor, self.view_var.get()
        bgr = lambda image: cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if view == VIEW_TRACKING:
            return self.tracking_image()
        if view == VIEW_DETECTIONS:
            return self.detection_image()
        if view == VIEW_MASKS:
            return np.hstack([bgr(p.mask), bgr(p.cleaned)])
        if view == VIEW_ORIGINAL:
            return np.hstack([p.frame, bgr(cv2.cvtColor(p.frame, cv2.COLOR_BGR2GRAY))])
        return np.vstack([np.hstack([p.frame, bgr(p.mask)]), np.hstack([bgr(p.cleaned), self.tracking_image()])])

    def show_frame(self):
        if self.processor is None or self.processor.frame is None or self.state == "comparing":
            return
        try:
            self.shown = self.current_image()
        except Exception as e:
            traceback.print_exc()
            self.stop()
            self.status_var.set(f"Error while drawing: {type(e).__name__}: {e} (traceback in the console)")
            return
        self.redraw()
        if self.state in ("running", "paused"):
            self.update_status()

    def redraw(self):
        if self.shown is None:
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return
        h, w = self.shown.shape[:2]
        scale = min(cw / w, ch / h)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        image = cv2.resize(self.shown, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo)

    def update_status(self):
        p = self.processor
        learning = " - learning the background" if p.index < p.params["skip"] else ""
        self.status_var.set(f"{'Paused, frame' if self.state == 'paused' else 'Frame'} {p.index} / {p.total - 1}{learning} | "
                            f"detected: {len(p.detections)} | in memory: {len(p.objects)} | ids so far: {len(p.life)}")

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------
    def save_images(self):
        p = self.processor
        if p is None or p.frame is None:
            self.status_var.set("Start the video first.")
            return
        if p.index < p.params["skip"]:
            self.status_var.set(f"Frame {p.index}: the model is still learning the background, nothing to save.")
            return
        os.makedirs(self.results, exist_ok=True)
        images = {"detection.png": self.detection_image(), "tracking.png": self.tracking_image(),
                  "mask_raw.png": p.mask, "mask_cleaned.png": p.cleaned}
        failed = [name for name, image in images.items() if not cv2.imwrite(os.path.join(self.results, name), image)]
        self.status_var.set(f"Could not save: {failed}" if failed else
                            f"Frame {p.index}: saved {', '.join(images)} to results/")

    def write_video(self):
        p = self.processor
        if p.index < p.params["skip"]:
            return
        if p.index == p.params["skip"] and self.record_var.get():
            os.makedirs(self.results, exist_ok=True)
            h, w = p.frame.shape[:2]
            self.writer = cv2.VideoWriter(os.path.join(self.results, "tracking.mp4"),
                                          cv2.VideoWriter_fourcc(*"mp4v"), p.fps, (w, h))
            if not self.writer.isOpened():
                self.writer = None
                self.record_var.set(False)
                raise RuntimeError("the output video could not be opened for writing")
        if self.writer is not None:
            self.writer.write(self.tracking_image())

    def release_writer(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    # ------------------------------------------------------------------
    # Comparison of parameter sets (in small portions, so the window stays responsive)
    # ------------------------------------------------------------------
    def start_comparison(self):
        self.stop()
        try:
            base = self.read_params()
            self.processor = Processor(self.path_var.get(), {**base, **COMPARISON[0][1]})
        except ValueError as e:
            self.status_var.set(str(e))
            return
        self.comparison_queue = [(name, {**base, **changes}) for name, changes in COMPARISON]
        self.table.delete(*self.table.get_children())
        self.table_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=4, before=self.canvas)
        self.state = "comparing"
        self.comparison_step()

    def comparison_step(self):
        self.job = None
        name, _ = self.comparison_queue[0]
        try:
            for _ in range(10):
                if self.processor.step():
                    continue
                s = self.processor.statistics()
                self.table.insert("", tk.END, values=(name, f"{s['objects']:.1f}", s["ids"], s["long"],
                                                      f"{s['median']:.0f}", f"{s['largest']:.1f}"))
                self.processor.close()
                self.comparison_queue.pop(0)
                if not self.comparison_queue:
                    self.stop()
                    self.status_var.set("Comparison finished. A lower number of ids is not always better: "
                                        "look at it together with the number of objects and the largest box.")
                    return
                self.processor = Processor(self.path_var.get(), self.comparison_queue[0][1])
                break
        except Exception as e:
            traceback.print_exc()
            self.stop()
            self.status_var.set(f"Error {type(e).__name__}: {e} (traceback in the console)")
            return
        done = len(COMPARISON) - len(self.comparison_queue)
        self.status_var.set(f"Comparing {done + 1} / {len(COMPARISON)}: {self.comparison_queue[0][0]} "
                            f"({self.processor.index + 1} / {self.processor.total} frames)")
        self.job = self.root.after(1, self.comparison_step)

    def on_close(self):
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = TrackingGUI(root)
    root.mainloop()
