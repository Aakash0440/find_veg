import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

class NDVIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🌱 NDVI Vegetation Detection Studio 🌿")
        self.root.geometry("1200x720")
        self.root.configure(bg="#121212")

        self.red = None
        self.nir = None
        self.ndvi = None

        self.create_ui()

    def create_ui(self):
        style = ttk.Style()
        style.theme_use("clam")

        # --- Force white text everywhere ---
        style.configure("TButton",
                        background="#2e7d32",
                        foreground="white",
                        font=("Segoe UI", 10, "bold"))
        style.configure("TLabel",
                        background="#121212",
                        foreground="white",
                        font=("Segoe UI", 11))
        style.configure("Horizontal.TScale",
                        background="#121212")

        control_frame = tk.Frame(self.root, bg="#121212")
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=15, pady=12)

        ttk.Button(control_frame, text="📂 Load Red Band", command=self.load_red).pack(side=tk.LEFT, padx=6)
        ttk.Button(control_frame, text="📂 Load NIR Band", command=self.load_nir).pack(side=tk.LEFT, padx=6)

        ttk.Label(control_frame, text="🌿 Vegetation Percentile Threshold").pack(side=tk.LEFT, padx=12)

        self.threshold_slider = tk.Scale(
            control_frame,
            from_=50, to=90,
            orient=tk.HORIZONTAL,
            length=220,
            bg="#121212",
            fg="white",
            troughcolor="#2e7d32",
            highlightthickness=0,
            command=self.update_display
        )
        self.threshold_slider.set(70)
        self.threshold_slider.pack(side=tk.LEFT)

        self.veg_label = ttk.Label(
            control_frame,
            text="🌱 Vegetation Area: -- %",
            font=("Segoe UI", 13, "bold")
        )
        self.veg_label.pack(side=tk.RIGHT, padx=20)

        # --------- Matplotlib ----------
        self.fig, self.ax = plt.subplots(2, 3, figsize=(14, 7))
        self.fig.patch.set_facecolor("#121212")

        for a in self.ax.flatten():
            a.set_facecolor("#1e1e1e")

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def load_red(self):
        path = filedialog.askopenfilename()
        if path:
            self.red = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
            self.try_process()

    def load_nir(self):
        path = filedialog.askopenfilename()
        if path:
            self.nir = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
            self.try_process()

    def try_process(self):
        if self.red is not None and self.nir is not None:
            self.nir = cv2.resize(self.nir, (self.red.shape[1], self.red.shape[0]))
            self.ndvi = (self.nir - self.red) / (self.nir + self.red + 1e-5)
            self.update_display()

    def update_display(self, event=None):
        if self.ndvi is None:
            return

        percentile = self.threshold_slider.get()
        threshold = np.percentile(self.ndvi, percentile)
        vegetation = self.ndvi > threshold

        veg_percent = (np.sum(vegetation) / vegetation.size) * 100
        self.veg_label.config(text=f"🌱 Vegetation Area: {veg_percent:.2f}%")

        for a in self.ax.flatten():
            a.clear()
            a.axis("off")

        self.ax[0,0].imshow(self.red, cmap='gray')
        self.ax[0,0].set_title("🔴 Red Band", color="white")

        self.ax[0,1].imshow(self.nir, cmap='gray')
        self.ax[0,1].set_title("🟣 NIR Band", color="white")

        nd = self.ax[0,2].imshow(self.ndvi, cmap='YlGn')
        self.ax[0,2].set_title("🌿 NDVI Map", color="white")
        self.fig.colorbar(nd, ax=self.ax[0,2], fraction=0.046)

        self.ax[1,0].imshow(vegetation, cmap='gray')
        self.ax[1,0].set_title("🌱 Vegetation Mask", color="white")

        overlay = cv2.cvtColor(self.red.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        overlay[vegetation] = [0, 255, 0]
        self.ax[1,1].imshow(overlay)
        self.ax[1,1].set_title("🌿 Vegetation Overlay", color="white")

        self.ax[1,2].hist(self.ndvi.ravel(), bins=50, color='lime')
        self.ax[1,2].set_title("📊 NDVI Histogram", color="white")

        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = NDVIApp(root)
    root.mainloop()
