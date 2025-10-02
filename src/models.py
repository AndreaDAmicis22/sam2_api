from pydantic import BaseModel
from typing import List, Optional

class InferRequest(BaseModel):
    image: str
    task: str
    points: Optional[List[List[float]]] = None
    labels: Optional[List[int]] = None
    box_coords: Optional[List[List[float]]] = None
