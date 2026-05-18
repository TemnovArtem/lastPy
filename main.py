import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from Lagrange import interpolate
from MNK import least_squares

# ── Набори точок ──────────────────────────────────────────────
DATASETS = {
    "5 точок": [
        (0, 0.5), (1, 0.9), (2, 1.5), (3, 2.8), (4, 4.2)
    ],
    "10 точок": [
        (0, -1), (1, 0.5), (2, 1.2), (3, 1.8), (4, 2.2),
        (5, 2.5), (6, 2.7), (7, 2.9), (8, 3.1), (9, 3.3)
    ],
    "20 точок": [
        (1, 5.0), (1.5, 4.8), (2, 4.5), (2.5, 4.3), (3, 4.0),
        (3.5, 3.8), (4, 3.5), (4.5, 3.3), (5, 3.0), (5.5, 2.8),
        (6, 2.5), (6.5, 2.3), (7, 2.0), (7.5, 1.8), (8, 1.5),
        (8.5, 1.3), (9, 1.0), (9.5, 0.8), (10, 0.5), (10.5, 0.3)
    ],
}

# ── Анімація ──────────────────────────────────────────────────
ANIM_STEPS = 60   # кадрів
ANIM_MS    = 10   # мс між кадрами


class App:
    """Головний клас tkinter-додатку."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Апроксимація функцій")
        self.root.resizable(True, True)

        self._anim_id   = None
        self._anim_step = 0
        self._lag_full  = None   # повні дані Лагранжа для анімації
        self._mnk_full  = None   # повні дані МНК для анімації

        self._build_ui()
        self._draw()

    # ── Побудова інтерфейсу ───────────────────────────────────
    def _build_ui(self):
        # Ліва панель керування
        ctrl = ttk.Frame(self.root, padding=10)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(ctrl, text="Набір точок:").pack(anchor=tk.W, pady=(0, 4))
        self.dataset_var = tk.StringVar(value="5 точок")
        for name in DATASETS:
            ttk.Radiobutton(
                ctrl, text=name, variable=self.dataset_var,
                value=name, command=self._on_change
            ).pack(anchor=tk.W)

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        ttk.Label(ctrl, text="Метод:").pack(anchor=tk.W, pady=(0, 4))
        self.method_var = tk.StringVar(value="both")
        for text, val in [("Обидва", "both"), ("Лагранж", "lagrange"), ("МНК", "mnk")]:
            ttk.Radiobutton(
                ctrl, text=text, variable=self.method_var,
                value=val, command=self._on_change
            ).pack(anchor=tk.W)

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        self.info_var = tk.StringVar(value="")
        ttk.Label(ctrl, textvariable=self.info_var, justify=tk.LEFT,
                  wraplength=160).pack(anchor=tk.W)

        # Область графіка
        self.fig, self.ax = plt.subplots(figsize=(8, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    # ── Обробники подій ───────────────────────────────────────
    def _on_change(self):
        """Викликається при зміні набору або методу."""
        if self._anim_id is not None:
            self.root.after_cancel(self._anim_id)
            self._anim_id = None
        self._draw()

    # ── Відрисовка ────────────────────────────────────────────
    def _draw(self):
        """Обчислює дані та запускає анімацію."""
        raw = DATASETS[self.dataset_var.get()]
        method = self.method_var.get()

        # Лагранж
        lx, ly, xv, yv = interpolate(raw)
        self._lag_full = (lx, ly)

        # МНК
        mx, my, _, _, coeffs = least_squares(raw)
        self._mnk_full = (mx, my)

        # Інфо про коефіцієнти МНК
        a, b = coeffs
        self.info_var.set(f"МНК коефіцієнти:\n  a = {a:.4f}\n  b = {b:.4f}")

        # Масштабування осей з відступом
        all_x = list(xv)
        all_y = list(yv)
        pad_x = (max(all_x) - min(all_x)) * 0.05 or 0.5
        pad_y = (max(all_y) - min(all_y)) * 0.05 or 0.5

        self.ax.clear()
        self.ax.set_xlim(min(all_x) - pad_x, max(all_x) + pad_x)
        self.ax.set_ylim(min(all_y) - pad_y, max(all_y) + pad_y)
        self.ax.set_title(f"Апроксимація — {self.dataset_var.get()}")
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.grid(True)

        # Початкові точки (завжди)
        self.ax.scatter(xv, yv, color="red", zorder=5, label="Точки")

        # Лінії (порожні — заповнюються анімацією)
        self._lag_line, = self.ax.plot([], [], color="blue",  label="Лагранж")
        self._mnk_line, = self.ax.plot([], [], color="green", label="МНК",
                                        linestyle="--")

        self.ax.legend()
        self.canvas.draw()

        # Запуск анімації
        self._method  = method
        self._anim_step = 0
        self._animate()

    def _animate(self):
        """Покроково домальовує криві."""
        step  = self._anim_step
        total = ANIM_STEPS
        n     = max(2, int(len(self._lag_full[0]) * (step + 1) / total))

        method = self._method

        if method in ("lagrange", "both"):
            lx, ly = self._lag_full
            self._lag_line.set_data(lx[:n], ly[:n])

        if method in ("mnk", "both"):
            mx, my = self._mnk_full
            self._mnk_line.set_data(mx[:n], my[:n])

        self.canvas.draw_idle()

        if step < total - 1:
            self._anim_step += 1
            self._anim_id = self.root.after(ANIM_MS, self._animate)
        else:
            self._anim_id = None


# ── Запуск ────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()