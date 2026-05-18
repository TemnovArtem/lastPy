import numpy as np
from pointModel import PointModel


def least_squares(raw_data: list[tuple[float, float]], degree: int = 1, num_points: int = 200):
    """Апроксимація методом найменших квадратів через numpy polyfit.

    Args:
        raw_data: список кортежів (x, y).
        degree: степінь полінома (1 — лінійний).
        num_points: кількість точок для побудови кривої.

    Returns:
        Tuple (x_smooth, y_smooth, x_value, y_value, coeffs).
    """
    points = [PointModel(pointOne=p[0], pointTwo=p[1]) for p in raw_data]
    x_value = [p.pointOne for p in points]
    y_value = [p.pointTwo for p in points]

    coeffs = np.polyfit(x_value, y_value, degree)
    model = np.poly1d(coeffs)
    x_smooth = np.linspace(min(x_value), max(x_value), num_points)
    y_smooth = model(x_smooth)

    return x_smooth, y_smooth, x_value, y_value, coeffs
