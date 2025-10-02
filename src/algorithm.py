import os
import torch
import numpy as np
from PIL import Image
import base64
import io
import sys
import matplotlib.pyplot as plt
import cv2
from typing import Optional, List

sys.path.append("/workspace/src/sam2")

from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.sam2_image_predictor import SAM2ImagePredictor


class SAM_model:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # sam2_checkpoint = "/workspace/src/sam2/checkpoints/sam2.1_hiera_tiny.pt"
        # model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
        sam2_checkpoint = "/workspace/src/sam2/checkpoints/sam2.1_hiera_small.pt"
        model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"

        self.model = build_sam2(model_cfg, sam2_checkpoint, device=self.device, apply_postprocessing=False)
        self.mask_generator = SAM2AutomaticMaskGenerator(self.model)
        self.predictor = SAM2ImagePredictor(self.model)

    @classmethod
    def available_tasks(cls):
        return ["auto_segmentation", "segment_with_points", "segment_with_bbox"]

#--------------------------------------------- CLASSIC INFERENCE -------------------------------------------------------------------------------
    
    def infer(
        self,
        image_b64: str,
        task: str,
        points: Optional[List[List[float]]] = None,
        labels: Optional[List[int]] = None,
        box_coords: Optional[List[List[float]]] = None):
        if task not in self.available_tasks():
            raise ValueError(f"Task {task} not supported")

        image = self._decode_image(image_b64)

        
        if task == "auto_segmentation":  #----------------------------------- AUTO SEGMENTATION -----------------------------------
            masks = self.mask_generator.generate(image)
            
            output_image_path = "/workspace/src/automatic_segmented_output.png"
            overlay_image = self._save_mask_overlay(image, masks, output_image_path)

            buffered = io.BytesIO()
            overlay_image.save(buffered, format="PNG")
            overlay_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
            
            return {
                "masks": masks_to_json(masks),
                "segmented_image_b64": overlay_b64
            }

        
        elif task == "segment_with_points":  #----------------------------------- SEGMENTATION WITH POINTS -----------------------------------
            if points is None or labels is None:
                raise ValueError("Both points and labels must be provided for segment_one_item")
            
            input_point = np.array(points)
            input_label = np.array(labels)
        
            self.predictor.set_image(image)
        
            masks, scores, _ = self.predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=False,
            )
        
            scores = [float(scores)] if np.isscalar(scores) else list(scores)
        
            overlay_image = self._save_masks_overlay(
                image, masks, scores, points=input_point, labels=input_label
            )
        
            buffered = io.BytesIO()
            overlay_image.save(buffered, format="PNG")
            overlay_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
            json_masks = []
            for i, mask in enumerate(masks):
                contours = mask_to_contours(mask)
                json_masks.append({
                    "score": float(scores[i]),
                    "contours": contours
                })
        
            return {
                "masks": json_masks,
                "segmented_image_b64": overlay_b64
            }

        
        elif task == "segment_with_bbox":  #------------------- SEGMENTATION WITH BBOX AND WITH POINTS -----------------------------------
            if points is None and box_coords is None:
                raise ValueError("At least points or box_coords must be provided for segment_with_bbox")
            
            input_point = np.array(points) if points is not None else None
            input_label = np.array(labels) if labels is not None else None
            input_boxes = np.array(box_coords) if box_coords is not None else None
        
            self.predictor.set_image(image)
        
            masks, scores, _ = self.predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                box=input_boxes if input_boxes is not None else None,
                multimask_output=False,
            )
        
            masks = np.array(masks)
            scores = [float(scores)] if np.isscalar(scores) else list(scores)
        
            overlay_image = self._save_masks_overlay(
                image,
                masks,
                scores,
                points=input_point,
                labels=input_label,
                box_coords=input_boxes
            )
        
            buffered = io.BytesIO()
            overlay_image.save(buffered, format="PNG")
            overlay_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
            json_masks = []
            for i, mask in enumerate(masks):
                contours = mask_to_contours(mask)
                json_masks.append({
                    "score": float(scores[i]),  
                    "contours": contours       
                })
        
            return {
                "masks": json_masks,
                "segmented_image_b64": overlay_b64
            }

    # -------------------------------------------------------- METHODS ------------------------------------------------------------------------

    def _decode_image(self, image_b64: str) -> np.ndarray:
        """Decodifica immagine da stringa base64 -> numpy array"""
        image_bytes = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return np.array(image)

    def _save_mask_overlay(self, image: np.ndarray, masks: list[dict], save_path: str) -> Image.Image:
        """Crea overlay dei segmenti colorati, salva su disco e ritorna PIL.Image"""
        np.random.seed(3)
        overlay = image.copy()
        for ann in sorted(masks, key=lambda x: x['area'], reverse=True):
            mask = ann['segmentation']
            color = (np.random.randint(0,255), np.random.randint(0,255), np.random.randint(0,255))
            overlay[mask] = (0.5*overlay[mask] + 0.5*np.array(color)).astype(np.uint8)

            # contorni
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contours = [cv2.approxPolyDP(c, 1, True) for c in contours]
            cv2.drawContours(overlay, contours, -1, (0,0,255), 1)

        pil_overlay = Image.fromarray(overlay)
        # pil_overlay.save(save_path)
        print(f"Overlay image saved to {save_path}")
        return pil_overlay


    def _save_masks_overlay(
            self,
            image: np.ndarray,
            masks: list[np.ndarray],
            scores: list[float],
            points: np.ndarray | None = None,
            labels: np.ndarray | None = None,
            box_coords: np.ndarray | None = None,
        ) -> Image.Image:
        """Crea overlay dei segmenti colorati per masks, gestendo sia 1 box che più box.""" 
        overlay = image.copy()
        np.random.seed(3)
    
        for mask in masks:
            mask = np.squeeze(mask)
            if mask.ndim != 2:
                continue
            color = np.random.randint(0, 255, size=3)
            overlay[mask.astype(bool)] = (
                0.5 * overlay[mask.astype(bool)] + 0.5 * color
            ).astype(np.uint8)
    
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            contours = [cv2.approxPolyDP(c, 1, True) for c in contours]
            cv2.drawContours(overlay, contours, -1, (0, 0, 255), 1)
    
        if points is not None and labels is not None:
            for (x, y), label in zip(points, labels):
                color = (0, 255, 0) if label == 1 else (255, 0, 0)
                cv2.drawMarker(
                    overlay, (int(x), int(y)),
                    color=color, markerType=cv2.MARKER_TILTED_CROSS,
                    markerSize=15, thickness=2
                )
    
        if box_coords is not None:
            for box in box_coords:
                x0, y0, x1, y1 = map(int, box)
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 255, 0), 2)
    
        pil_overlay = Image.fromarray(overlay)
        return pil_overlay


def mask_to_contours(mask: np.ndarray) -> list:
    """
    Converte una mask binaria in lista di contorni (poligoni) con approssimazione di 1 pixel.
    
    Parametri:
        mask: np.ndarray
            Maschera binaria (bool, int, float). Può essere 2D o 3D singleton (1,H,W).
    
    Ritorna:
        List[List[List[int]]]: lista di poligoni [[x,y], ...]
    """
    # Se la maschera è 3D singleton, riducila a 2D
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    elif mask.ndim != 2:
        mask = mask.squeeze()
        if mask.ndim != 2:
            raise ValueError(f"mask deve essere 2D dopo squeeze, shape ricevuta: {mask.shape}")

    # Assicura valori numerici validi
    mask = np.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0)

    mask_uint8 = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [cv2.approxPolyDP(c, 1, True) for c in contours]
    return [c.reshape(-1, 2).tolist() for c in contours]
    

def masks_to_json(masks: list[dict]) -> list[dict]:
    """Converte le maschere SAM in un formato serializzabile JSON con contorni."""
    results = []
    for m in masks:
        contours = mask_to_contours(m["segmentation"])
        results.append({
            "area": int(m["area"]),
            "bbox": [float(x) for x in m["bbox"]],
            "predicted_iou": float(m["predicted_iou"]),
            "stability_score": float(m["stability_score"]),
            "crop_box": [float(x) for x in m["crop_box"]],
            "contours": contours
        })
    print("Conversion to JSON with contours completed!")
    return results

