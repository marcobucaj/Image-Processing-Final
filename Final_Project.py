import logging
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageTk
from skimage.color import rgb2ycbcr, ycbcr2rgb

logging.getLogger("tifffile").setLevel(logging.ERROR)

def calculate_mean_and_std(image):
    N, M = image.shape
    total_pixels = N * M
    mean_val = np.sum(image) / total_pixels
    variance = np.sum((image - mean_val) ** 2) / total_pixels
    std_val = np.sqrt(variance)
    return float(mean_val), float(std_val)

def evaluate_rmse_psnr(image_clean, image_test, L=256):
    N, M = image_clean.shape
    total_pixels = N * M
    mse = np.sum((image_clean.astype(np.float64) - image_test.astype(np.float64)) ** 2) / total_pixels
    rmse = np.sqrt(mse)
    if rmse == 0:
        return 0.0, float('inf')
    psnr = 20.0 * np.log10((L - 1) / rmse)
    return float(rmse), float(psnr)

def add_gaussian_noise(image, noise_coeff):
    _, img_std = calculate_mean_and_std(image)
    sigma_noise = noise_coeff * img_std
    N, M = image.shape
    total_pixels = N * M
    num_pairs = (total_pixels + 1) // 2
    u1 = np.random.uniform(1e-10, 1.0, num_pairs)
    u2 = np.random.uniform(1e-10, 1.0, num_pairs)
    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * np.pi * u2
    z1 = radius * np.cos(angle)
    z2 = radius * np.sin(angle)
    gaussian_field = np.empty(num_pairs * 2)
    gaussian_field[0::2] = z1
    gaussian_field[1::2] = z2
    eta = (gaussian_field[:total_pixels] * sigma_noise).reshape(N, M)
    noisy_image = image.astype(np.float64) + eta
    return np.clip(noisy_image, 0.0, 255.0)

def add_impulse_noise(image, noise_type, corruption_rate):
    noisy_img = np.copy(image)
    N, M = noisy_img.shape
    total_pixels = N * M
    num_corrupted = int(total_pixels * corruption_rate)
    flat_indices = np.random.choice(total_pixels, num_corrupted, replace=False)
    row_idx = flat_indices // M
    col_idx = flat_indices % M
    if noise_type == 'random':
        noisy_img[row_idx, col_idx] = np.random.randint(0, 256, num_corrupted)
    elif noise_type == 'salt_and_pepper':
        salt_vs_pepper = np.random.choice([0, 255], num_corrupted)
        noisy_img[row_idx, col_idx] = salt_vs_pepper
    return noisy_img

def mirror_image_3x3(image):
    N, M = image.shape
    C = np.zeros((N + 2, M + 2), dtype=np.float64)
    C[1 : N + 1, 1 : M + 1] = image
    C[0, 1 : M + 1] = image[0, :]
    C[N + 1, 1 : M + 1] = image[N - 1, :]
    C[:, 0] = C[:, 1]
    C[:, M + 1] = C[:, M]
    return C

def median_filter(image, kernel=3):
    N, M = image.shape
    padded_img = mirror_image_3x3(image)
    filtered_img = np.zeros((N, M), dtype=np.float64)
    for x in range(N):
        for y in range(M):
            local_window = padded_img[x : x + kernel, y : y + kernel]
            filtered_img[x, y] = np.median(local_window)
    return filtered_img

def rank_order_ev_mean_filter_3x3(image, epsilon_v):
    N, M = image.shape
    padded_img = mirror_image_3x3(image)
    filtered_img = np.zeros((N, M), dtype=np.float64)
    for i in range(N):
        for j in range(M):
            local_window = padded_img[i : i + 3, j : j + 3]
            center_pixel = padded_img[i + 1, j + 1]
            ev_mask = np.abs(local_window - center_pixel) <= epsilon_v
            ev_set = local_window[ev_mask]
            filtered_img[i, j] = np.mean(ev_set)
    return filtered_img

def median_filter_color(image_rgb, mode="rgb"):
    if mode == "rgb":
        filtered_rgb = np.zeros_like(image_rgb, dtype=np.float64)
        for c in range(3):
            filtered_rgb[:, :, c] = median_filter(image_rgb[:, :, c], kernel=3)
        return np.clip(filtered_rgb, 0.0, 255.0)
    elif mode == "y":
        ycbcr = rgb2ycbcr(image_rgb / 255.0)
        ycbcr[:, :, 0] = median_filter(ycbcr[:, :, 0], kernel=3)
        recreated_rgb = np.clip(ycbcr2rgb(ycbcr) * 255.0, 0.0, 255.0)
        return recreated_rgb
    else:
        raise ValueError("Mode must be 'rgb' or 'y'.")

def evaluate_color_image(clean_rgb, test_rgb):
    metrics = {}
    channel_names = ["R", "G", "B"]
    for idx, ch in enumerate(channel_names):
        metrics[ch] = evaluate_rmse_psnr(clean_rgb[:, :, idx], test_rgb[:, :, idx])
    y_clean = rgb2ycbcr(clean_rgb / 255.0)[:, :, 0]
    y_test = rgb2ycbcr(test_rgb / 255.0)[:, :, 0]
    metrics["Y"] = evaluate_rmse_psnr(y_clean, y_test)
    return metrics

def drid_median_filter_3x3(image, rank_threshold=2, brightness_threshold=25.0):
    N, M = image.shape
    # Extend borders using 3x3 mirror padding
    padded_img = mirror_image_3x3(image)
    # Start with a copy so uncorrupted pixels remain untouched
    filtered_img = np.copy(image).astype(np.float64)
    # Clamp rank threshold m to valid 3x3 bounds [1, 4]
    m = max(1, min(4, int(rank_threshold)))
    # Process every pixel in the image
    for i in range(N):
        for j in range(M):
            # Extract and sort the 9 pixels in the local 3x3 window
            window = padded_img[i : i + 3, j : j + 3].ravel()
            center = padded_img[i + 1, j + 1]
            sorted_vals = np.sort(window)
            # Find the rank (1 to 9) of the center pixel closest to the median (rank 5)
            matches = np.where(sorted_vals == center)[0]
            best_idx = matches[np.argmin(np.abs(matches - 4))]
            rank = best_idx + 1
            # Flag as dark impulse if rank <= m and gap to rank (m + 1) meets threshold Q
            if rank <= m and (sorted_vals[m] - center) >= brightness_threshold:
                filtered_img[i, j] = sorted_vals[4]
            # Flag as bright impulse if rank >= 10 - m and gap to rank (9 - m) meets threshold Q
            elif rank >= 10 - m and (center - sorted_vals[8 - m]) >= brightness_threshold:
                filtered_img[i, j] = sorted_vals[4]
    return filtered_img

def drid_median_filter_color(image_rgb, mode="rgb", rank_threshold=2, brightness_threshold=25.0):
    # Apply DRID + Median independently to R, G, and B channels
    if mode == "rgb":
        filtered_rgb = np.zeros_like(image_rgb, dtype=np.float64)
        for c in range(3):
            filtered_rgb[:, :, c] = drid_median_filter_3x3(
                image_rgb[:, :, c], rank_threshold, brightness_threshold
            )
        return np.clip(filtered_rgb, 0.0, 255.0)
    # Convert to YCbCr, filter only the Y (luminosity) channel, and convert back to RGB
    elif mode == "y":
        ycbcr = rgb2ycbcr(image_rgb / 255.0)
        ycbcr[:, :, 0] = drid_median_filter_3x3(
            ycbcr[:, :, 0], rank_threshold, brightness_threshold
        )
        return np.clip(ycbcr2rgb(ycbcr) * 255.0, 0.0, 255.0)
    else:
        raise ValueError("Mode must be 'rgb' or 'y'.")

def ev_filter_color(image_rgb, mode="rgb", epsilon_v=None):
    # Apply 3x3 Rank-Order EV (Mean) independently to R, G, and B channels
    if mode == "rgb":
        filtered_rgb = np.zeros_like(image_rgb, dtype=np.float64)
        for c in range(3):
            channel = image_rgb[:, :, c]
            # Use noisy channel std dev when no custom epsilon_v is provided
            eps = calculate_mean_and_std(channel)[1] if epsilon_v is None else epsilon_v
            filtered_rgb[:, :, c] = rank_order_ev_mean_filter_3x3(channel, eps)
        return np.clip(filtered_rgb, 0.0, 255.0)
    # Convert to YCbCr, filter only the Y (luminosity) channel, and convert back to RGB
    elif mode == "y":
        ycbcr = rgb2ycbcr(image_rgb / 255.0)
        y_channel = ycbcr[:, :, 0]
        eps = calculate_mean_and_std(y_channel)[1] if epsilon_v is None else epsilon_v
        ycbcr[:, :, 0] = rank_order_ev_mean_filter_3x3(y_channel, eps)
        return np.clip(ycbcr2rgb(ycbcr) * 255.0, 0.0, 255.0)
    else:
        raise ValueError("Mode must be 'rgb' or 'y'.")

def apply_noise_model(image, noise_kind, param_value, color_mode="rgb"):
    # Handle 2D grayscale images directly
    if image.ndim == 2:
        if noise_kind == "gaussian":
            return add_gaussian_noise(image, param_value)
        return add_impulse_noise(image, "random", param_value)
    # Handle 3D RGB images either per-channel or on the Y channel only
    if color_mode == "rgb":
        noisy_rgb = np.zeros_like(image, dtype=np.float64)
        for c in range(3):
            if noise_kind == "gaussian":
                noisy_rgb[:, :, c] = add_gaussian_noise(image[:, :, c], param_value)
            else:
                noisy_rgb[:, :, c] = add_impulse_noise(image[:, :, c], "random", param_value)
        return np.clip(noisy_rgb, 0.0, 255.0)
    else:
        ycbcr = rgb2ycbcr(image / 255.0)
        if noise_kind == "gaussian":
            ycbcr[:, :, 0] = add_gaussian_noise(ycbcr[:, :, 0], param_value)
        else:
            ycbcr[:, :, 0] = add_impulse_noise(ycbcr[:, :, 0], "random", param_value)
        return np.clip(ycbcr2rgb(ycbcr) * 255.0, 0.0, 255.0)

def compute_statistics_summary(clean_img, test_img):
    # Return mean, std, RMSE, and PSNR for either grayscale or color images
    if clean_img.ndim == 2:
        mean_val, std_val = calculate_mean_and_std(test_img)
        rmse_val, psnr_val = evaluate_rmse_psnr(clean_img, test_img)
        return {
            "Gray": {
                "mean": mean_val,
                "std": std_val,
                "rmse": rmse_val,
                "psnr": psnr_val,
            }
        }
    # For RGB images, compute stats for R, G, B, and Y channels
    err_metrics = evaluate_color_image(clean_img, test_img)
    y_test = rgb2ycbcr(test_img / 255.0)[:, :, 0]
    summary = {}
    for idx, ch in enumerate(["R", "G", "B"]):
        mean_val, std_val = calculate_mean_and_std(test_img[:, :, idx])
        rmse_val, psnr_val = err_metrics[ch]
        summary[ch] = {"mean": mean_val, "std": std_val, "rmse": rmse_val, "psnr": psnr_val}
    y_mean, y_std = calculate_mean_and_std(y_test)
    y_rmse, y_psnr = err_metrics["Y"]
    summary["Y"] = {"mean": y_mean, "std": y_std, "rmse": y_rmse, "psnr": y_psnr}
    return summary

class NonlinearFilterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CMPT-477 Project 5: Nonlinear Spatial Image Filtering System")
        self.root.geometry("1260x820")
        # Image state buffers (stored as float64 in [0, 255])
        self.clean_img = None
        self.noisy_img = None
        self.filtered_img = None
        self.photo_refs = {}
        # Control variables
        self.color_mode_var = tk.StringVar(value="rgb")
        self.noise_type_var = tk.StringVar(value="gaussian")
        self.noise_param_var = tk.StringVar(value="0.20")
        self.filter_type_var = tk.StringVar(value="median")
        self.drid_m_var = tk.StringVar(value="2")
        self.drid_q_var = tk.StringVar(value="25.0")
        self.ev_auto_var = tk.BooleanVar(value=True)
        self.ev_val_var = tk.StringVar(value="30.0")
        self.status_var = tk.StringVar(value="Load an image to begin.")
        self._build_ui()

    def _build_ui(self):
        top_frame = ttk.Frame(self.root, padding=8)
        top_frame.pack(fill=tk.X)
        ttk.Button(top_frame, text="Load Clean Image", command=self.load_clean_image).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="Load Noisy Image", command=self.load_noisy_image).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="Reset Noisy to Clean", command=self.reset_to_clean).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="Save Filtered Image", command=self.save_filtered_image).pack(side=tk.LEFT, padx=4)

        ttk.Separator(top_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        ttk.Label(top_frame, text="Color Mode:").pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(top_frame, text="Separate RGB Channels", variable=self.color_mode_var, value="rgb").pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(top_frame, text="Luminosity (Y) Only", variable=self.color_mode_var, value="y").pack(side=tk.LEFT, padx=4)

        # Middle controls frame holding Noise Modeling and Nonlinear Filter controls
        controls_frame = ttk.Frame(self.root, padding=6)
        controls_frame.pack(fill=tk.X)

        # Noise Modeling subpanel
        noise_box = ttk.LabelFrame(controls_frame, text="Noise Modeling", padding=8)
        noise_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)

        ttk.Radiobutton(
            noise_box, text="Additive Gaussian (coeff * sigma)",
            variable=self.noise_type_var, value="gaussian", command=self._on_noise_type_change
        ).grid(row=0, column=0, sticky=tk.W, padx=4, pady=2)
        ttk.Radiobutton(
            noise_box, text="Random Impulse (corruption rate)",
            variable=self.noise_type_var, value="impulse", command=self._on_noise_type_change
        ).grid(row=1, column=0, sticky=tk.W, padx=4, pady=2)

        self.noise_param_label = ttk.Label(noise_box, text="Noise Coeff (e.g. 0.20):")
        self.noise_param_label.grid(row=0, column=1, sticky=tk.E, padx=6)
        ttk.Entry(noise_box, textvariable=self.noise_param_var, width=10).grid(row=0, column=2, padx=4)
        self.apply_noise_btn = ttk.Button(noise_box, text="Apply Noise", command=self.apply_noise)
        self.apply_noise_btn.grid(row=1, column=1, columnspan=2, sticky=tk.EW, padx=6, pady=2)

        # Nonlinear Spatial Filters subpanel
        filter_box = ttk.LabelFrame(controls_frame, text="Nonlinear Filters (3x3 Window)", padding=8)
        filter_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)

        ttk.Radiobutton(filter_box, text="1) Median Filter (3x3)", variable=self.filter_type_var, value="median").grid(row=0, column=0, sticky=tk.W, padx=4)
        ttk.Radiobutton(filter_box, text="2) DRID + Median Filter (3x3)", variable=self.filter_type_var, value="drid").grid(row=1, column=0, sticky=tk.W, padx=4)
        ttk.Radiobutton(filter_box, text="3) Rank-Order EV Mean Filter (3x3)", variable=self.filter_type_var, value="ev").grid(row=2, column=0, sticky=tk.W, padx=4)

        # DRID parameter inputs
        ttk.Label(filter_box, text="DRID Rank m (1-4):").grid(row=1, column=1, sticky=tk.E, padx=4)
        ttk.Entry(filter_box, textvariable=self.drid_m_var, width=6).grid(row=1, column=2, padx=2)
        ttk.Label(filter_box, text="Diff Q:").grid(row=1, column=3, sticky=tk.E, padx=4)
        ttk.Entry(filter_box, textvariable=self.drid_q_var, width=6).grid(row=1, column=4, padx=2)

        # EV parameter inputs
        ttk.Checkbutton(filter_box, text="Auto EV (Std Dev)", variable=self.ev_auto_var).grid(row=2, column=1, columnspan=2, sticky=tk.W, padx=4)
        ttk.Label(filter_box, text="Custom EV:").grid(row=2, column=3, sticky=tk.E, padx=4)
        ttk.Entry(filter_box, textvariable=self.ev_val_var, width=6).grid(row=2, column=4, padx=2)

        self.apply_filter_btn = ttk.Button(filter_box, text="Run Selected Filter", command=self.apply_filter)
        self.apply_filter_btn.grid(row=0, column=1, columnspan=4, sticky=tk.EW, padx=6, pady=2)

        # Three-panel image viewer
        display_frame = ttk.Frame(self.root, padding=6)
        display_frame.pack(fill=tk.BOTH, expand=True)

        self.image_labels = {}
        titles = [("clean", "Original (Clean) Image"), ("noisy", "Noisy / Input Image"), ("filtered", "Filtered Output Image")]
        for col_idx, (key, title) in enumerate(titles):
            panel = ttk.LabelFrame(display_frame, text=title, padding=4)
            panel.grid(row=0, column=col_idx, sticky=tk.NSEW, padx=4, pady=4)
            display_frame.columnconfigure(col_idx, weight=1)
            display_frame.rowconfigure(0, weight=1)
            lbl = ttk.Label(panel, text="No Image Loaded", anchor=tk.CENTER)
            lbl.pack(fill=tk.BOTH, expand=True)
            self.image_labels[key] = lbl

        # Statistical Characteristics readout panel with vertical scrollbar
        stats_frame = ttk.LabelFrame(self.root, text="Statistical Characteristics (Mean, Std Dev, RMSE, PSNR)", padding=6)
        stats_frame.pack(fill=tk.X, padx=8, pady=4)

        stats_scroll = ttk.Scrollbar(stats_frame, orient=tk.VERTICAL)
        self.stats_text = tk.Text(stats_frame, height=11, font=("Consolas", 9), yscrollcommand=stats_scroll.set, state=tk.DISABLED)
        stats_scroll.config(command=self.stats_text.yview)
        stats_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Bottom status bar
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding=4)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _on_noise_type_change(self):
        # Update default noise parameter hint when toggling Gaussian vs Impulse
        if self.noise_type_var.get() == "gaussian":
            self.noise_param_label.config(text="Noise Coeff (e.g. 0.20):")
            self.noise_param_var.set("0.20")
        else:
            self.noise_param_label.config(text="Corruption Rate (e.g. 0.05):")
            self.noise_param_var.set("0.05")

    def _read_image_file(self, path):
        # Load image via imageio and strip alpha channel if present
        raw = iio.imread(path)
        if raw.ndim == 3 and raw.shape[2] >= 3:
            return raw[:, :, :3].astype(np.float64)
        return raw.astype(np.float64)

    def load_clean_image(self):
        path = filedialog.askopenfilename(
            title="Select Clean Image",
            filetypes=[("Image Files", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"), ("All Files", "*.*")]
        )
        if not path:
            return
        self.clean_img = self._read_image_file(path)
        self.noisy_img = np.copy(self.clean_img)
        self.filtered_img = None
        self._update_preview("clean", self.clean_img)
        self._update_preview("noisy", self.noisy_img)
        self.image_labels["filtered"].config(image="", text="Run a filter to see output")
        self._refresh_statistics()
        mode_tag = "RGB Color" if self.clean_img.ndim == 3 else "Grayscale"
        self.status_var.set(f"Loaded clean image: {os.path.basename(path)} ({self.clean_img.shape[1]}x{self.clean_img.shape[0]}, {mode_tag})")

    def load_noisy_image(self):
        path = filedialog.askopenfilename(
            title="Select Pre-Corrupted / Noisy Image",
            filetypes=[("Image Files", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"), ("All Files", "*.*")]
        )
        if not path:
            return
        loaded = self._read_image_file(path)
        if self.clean_img is not None and loaded.shape != self.clean_img.shape:
            messagebox.showerror("Dimension Mismatch", "Noisy image dimensions must match the loaded clean image.")
            return
        self.noisy_img = loaded
        self.filtered_img = None
        self._update_preview("noisy", self.noisy_img)
        self.image_labels["filtered"].config(image="", text="Run a filter to see output")
        self._refresh_statistics()
        self.status_var.set(f"Loaded noisy image: {os.path.basename(path)}")

    def reset_to_clean(self):
        if self.clean_img is None:
            return
        self.noisy_img = np.copy(self.clean_img)
        self.filtered_img = None
        self._update_preview("noisy", self.noisy_img)
        self.image_labels["filtered"].config(image="", text="Run a filter to see output")
        self._refresh_statistics()
        self.status_var.set("Reset input image back to clean original.")

    def save_filtered_image(self):
        if self.filtered_img is None:
            messagebox.showinfo("No Output", "Run a filter before saving.")
            return
        path = filedialog.asksaveasfilename(
            title="Save Filtered Image",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("TIFF Image", "*.tif")]
        )
        if not path:
            return
        iio.imwrite(path, np.uint8(np.clip(np.round(self.filtered_img), 0, 255)))
        self.status_var.set(f"Saved filtered image to {os.path.basename(path)}")

    def apply_noise(self):
        if self.clean_img is None:
            messagebox.showwarning("No Image", "Load a clean image first.")
            return
        try:
            param_val = float(self.noise_param_var.get())
            if param_val <= 0:
                raise ValueError
            if self.noise_type_var.get() == "impulse" and param_val >= 1.0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Parameter", "Enter a valid positive number (for impulse rate, use a value between 0 and 1).")
            return
        noise_kind = self.noise_type_var.get()
        color_mode = self.color_mode_var.get()
        self.noisy_img = apply_noise_model(self.clean_img, noise_kind, param_val, color_mode)
        self.filtered_img = None
        self._update_preview("noisy", self.noisy_img)
        self.image_labels["filtered"].config(image="", text="Run a filter to see output")
        self._refresh_statistics()
        self.status_var.set(f"Applied {noise_kind} noise (param={param_val}, mode={color_mode.upper()}).")

    def apply_filter(self):
        if self.noisy_img is None:
            messagebox.showwarning("No Input", "Load an image first.")
            return
        filter_choice = self.filter_type_var.get()
        color_mode = self.color_mode_var.get()
        # Parse filter-specific parameters before launching worker thread
        try:
            drid_m = int(self.drid_m_var.get())
            drid_q = float(self.drid_q_var.get())
            ev_val = None if self.ev_auto_var.get() else float(self.ev_val_var.get())
        except ValueError:
            messagebox.showerror("Invalid Parameter", "Check DRID (m, Q) or EV parameter values.")
            return
        # Disable action buttons while filtering runs in the background
        self.apply_filter_btn.config(state=tk.DISABLED)
        self.apply_noise_btn.config(state=tk.DISABLED)
        self.status_var.set("Filtering image... please wait.")
        source_copy = np.copy(self.noisy_img)
        
        def worker():
            if source_copy.ndim == 2:
                if filter_choice == "median":
                    result = median_filter(source_copy, kernel=3)
                elif filter_choice == "drid":
                    result = drid_median_filter_3x3(source_copy, drid_m, drid_q)
                else:
                    eps = calculate_mean_and_std(source_copy)[1] if ev_val is None else ev_val
                    result = rank_order_ev_mean_filter_3x3(source_copy, eps)
                result = np.clip(result, 0.0, 255.0)
            else:
                if filter_choice == "median":
                    result = median_filter_color(source_copy, mode=color_mode)
                elif filter_choice == "drid":
                    result = drid_median_filter_color(
                        source_copy, mode=color_mode, rank_threshold=drid_m, brightness_threshold=drid_q
                    )
                else:
                    result = ev_filter_color(source_copy, mode=color_mode, epsilon_v=ev_val)
            self.root.after(0, lambda: self._on_filter_complete(result, filter_choice, color_mode))

        threading.Thread(target=worker, daemon=True).start()

    def _on_filter_complete(self, result, filter_choice, color_mode):
        self.filtered_img = result
        self._update_preview("filtered", self.filtered_img)
        self._refresh_statistics()
        self.apply_filter_btn.config(state=tk.NORMAL)
        self.apply_noise_btn.config(state=tk.NORMAL)
        self.status_var.set(f"Completed {filter_choice.upper()} filtering (mode={color_mode.upper()}).")

    def _update_preview(self, key, img_array):
        # Convert float64 array to PIL image and scale proportionally to fit preview panel
        uint8_img = np.uint8(np.clip(np.round(img_array), 0, 255))
        pil_img = Image.fromarray(uint8_img)
        pil_img.thumbnail((380, 380))
        tk_img = ImageTk.PhotoImage(pil_img)
        self.photo_refs[key] = tk_img
        self.image_labels[key].config(image=tk_img, text="")

    def _format_stats_block(self, label, stats_dict, include_error=True):
        lines = [f"[{label}]"]
        for ch, vals in stats_dict.items():
            if include_error:
                psnr_str = "inf" if np.isinf(vals["psnr"]) else f"{vals['psnr']:.2f} dB"
                lines.append(
                    f"  {ch:4s} | Mean: {vals['mean']:7.3f} | Std: {vals['std']:7.3f} | RMSE: {vals['rmse']:7.3f} | PSNR: {psnr_str}"
                )
            else:
                lines.append(
                    f"  {ch:4s} | Mean: {vals['mean']:7.3f} | Std: {vals['std']:7.3f}"
                )
        return "\n".join(lines)

    def _refresh_statistics(self):
        blocks = []
        if self.clean_img is not None:
            clean_stats = compute_statistics_summary(self.clean_img, self.clean_img)
            blocks.append(self._format_stats_block("Original (Clean)", clean_stats, include_error=False))
        if self.noisy_img is not None:
            ref = self.clean_img if self.clean_img is not None else self.noisy_img
            noisy_stats = compute_statistics_summary(ref, self.noisy_img)
            blocks.append(self._format_stats_block("Noisy / Input vs Clean", noisy_stats, include_error=(self.clean_img is not None)))
        if self.filtered_img is not None:
            ref = self.clean_img if self.clean_img is not None else self.noisy_img
            filt_stats = compute_statistics_summary(ref, self.filtered_img)
            blocks.append(self._format_stats_block("Filtered Output vs Clean", filt_stats, include_error=(self.clean_img is not None)))
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete("1.0", tk.END)
        self.stats_text.insert(tk.END, "\n\n".join(blocks))
        self.stats_text.config(state=tk.DISABLED)

if __name__ == "__main__":
    root = tk.Tk()
    app = NonlinearFilterApp(root)
    root.mainloop()
