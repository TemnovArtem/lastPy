from pydantic import BaseModel


class PointModel(BaseModel):
    """Модель точки з двома координатами.

    Args:
        pointOne: координата X.
        pointTwo: координата Y.
    """
    pointOne: float
    pointTwo: float