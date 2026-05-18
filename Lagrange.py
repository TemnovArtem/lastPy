import numpy as np
from scipy.interpolate import interp1d
from pointModel import PointModel


def interpolate(raw_data: list[tuple[float, float]], num_points: int = 200):
    """Лінійна інтерполяція через scipy interp1d.

    Args:
        raw_data: список кортежів (x, y).
        num_points: кількість точок для побудови кривої.

    Returns:
        Tuple (x_smooth, y_smooth, x_value, y_value).
    """
    points = [PointModel(pointOne=p[0], pointTwo=p[1]) for p in raw_data]
    x_value = [p.pointOne for p in points]
    y_value = [p.pointTwo for p in points]

    poly = interp1d(x_value, y_value, kind='linear')
    x_smooth = np.linspace(min(x_value), max(x_value), num_points)
    y_smooth = poly(x_smooth)

    return x_smooth, y_smooth, x_value, y_value