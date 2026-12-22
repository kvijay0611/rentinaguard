import base64
import threading

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.models import GRADE_LABELS, MODEL_REGISTRY

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
DISPLAY_MAX_SIDE = 1024
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

DISCLAIMER = (
    "RetinaGuard AI is a screening aid for research and demonstration. "
    "It is not a medical diagnosis. Results should be reviewed by a qualified eye-care professional."
)


class InferenceError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class GradCAM:
    """Grad-CAM on the EfficientNet-B0 conv_head layer, matching the notebook."""

    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inputs, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x, target_index: int | None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        output = self.model(x)
        score = output[0] if isinstance(output, tuple) else output

        if target_index is None or score.shape[1] == 1:
            score.sum().backward()
        else:
            score[:, target_index].sum().backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM did not capture activations or gradients")

        gradients = self.gradients.detach()
        activations = self.activations.detach()
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.squeeze().cpu().numpy()

    def close(self):
        for handle in self._handles:
            handle.remove()


def decode_image(data: bytes, filename: str | None) -> np.ndarray:
    if not data:
        raise InferenceError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise InferenceError("The uploaded image is larger than 15 MB.", status_code=413)

    if filename:
        suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if suffix and suffix not in ALLOWED_EXTENSIONS:
            raise InferenceError(
                "Unsupported file type. Upload a PNG, JPG, JPEG, WEBP, BMP, or TIFF image."
            )

    buffer = np.frombuffer(data, dtype=np.uint8)
    image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise InferenceError("Could not read the uploaded file as an image.")

    height, width = image_bgr.shape[:2]
    if height < 32 or width < 32:
        raise InferenceError("The image is too small to analyse.")

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def preprocess(image_rgb: np.ndarray, size: int, device: torch.device) -> torch.Tensor:
    """Match Albumentations Resize + ImageNet Normalize + ToTensorV2."""
    resized = cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))
    return tensor.unsqueeze(0).to(device)


def assess_quality(image_rgb: np.ndarray) -> dict:
    """Lightweight image checks reported alongside the prediction.

    These checks do not change the model decision. They give the frontend a
    signal when an upload is unusually dark, bright, or blurred.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    issues = []
    if brightness < 20:
        issues.append("The image is very dark.")
    elif brightness > 235:
        issues.append("The image is very bright.")
    if blur_score < 15:
        issues.append("The image appears blurred.")

    return {
        "acceptable": len(issues) == 0,
        "brightness": round(brightness, 2),
        "sharpness": round(blur_score, 2),
        "issues": issues,
    }


def recommendation_for(grade: int) -> str:
    if grade == 0:
        return "No DR detected. Routine screening."
    if grade == 1:
        return "Mild DR. Monitor and re-screen in 12 months."
    if grade == 2:
        return "Moderate DR. Refer to ophthalmologist."
    return "Severe / Proliferative DR. Urgent referral."


def _fit_for_display(image_rgb: np.ndarray) -> np.ndarray:
    height, width = image_rgb.shape[:2]
    longest = max(height, width)
    if longest <= DISPLAY_MAX_SIDE:
        return image_rgb
    scale = DISPLAY_MAX_SIDE / longest
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return cv2.resize(image_rgb, new_size, interpolation=cv2.INTER_AREA)


def encode_png(image_rgb: np.ndarray) -> str:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise InferenceError("Could not encode the result image.", status_code=500)
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def coral_decode(logits: torch.Tensor) -> tuple[int, torch.Tensor]:
    probs = torch.sigmoid(logits)
    grade = int((probs > 0.5).sum(dim=1).item())
    return grade, probs


class RetinaGuardService:
    def __init__(self, device: torch.device):
        self.device = device
        self.models: dict[str, torch.nn.Module] = {}
        self.cams: dict[str, GradCAM] = {}
        self.load_errors: dict[str, str] = {}
        self.lock = threading.Lock()

    def load(self, loader) -> None:
        for model_id in MODEL_REGISTRY:
            try:
                model = loader(model_id, self.device)
                self.models[model_id] = model
                self.cams[model_id] = GradCAM(model, model.backbone.conv_head)
            except Exception as exc:
                self.load_errors[model_id] = str(exc)

    def available_models(self) -> list[dict]:
        items = []
        for model_id, spec in MODEL_REGISTRY.items():
            items.append(
                {
                    "id": model_id,
                    "label": spec["label"],
                    "checkpoint": spec["filename"],
                    "architecture": spec["architecture"],
                    "input_size": spec["input_size"],
                    "validation_qwk": spec["validation_qwk"],
                    "default": spec["default"],
                    "loaded": model_id in self.models,
                    "error": self.load_errors.get(model_id),
                }
            )
        return items

    def predict(
        self,
        image_bytes: bytes,
        filename: str | None,
        model_id: str,
        conf_threshold: float,
        other_threshold: float,
        include_images: bool = True,
    ) -> dict:
        if model_id not in MODEL_REGISTRY:
            raise InferenceError(
                f"Unknown model '{model_id}'. Choose one of: {', '.join(MODEL_REGISTRY)}."
            )
        if model_id not in self.models:
            detail = self.load_errors.get(model_id, "The model is not loaded.")
            raise InferenceError(f"Model '{model_id}' is unavailable. {detail}", status_code=503)

        spec = MODEL_REGISTRY[model_id]
        image_rgb = decode_image(image_bytes, filename)
        input_tensor = preprocess(image_rgb, spec["input_size"], self.device)
        model = self.models[model_id]
        quality = assess_quality(image_rgb)

        with self.lock:
            with torch.no_grad():
                dr_out, other_logits = model(input_tensor)
                other_prob = float(torch.sigmoid(other_logits).item())

                if spec["architecture"] == "classification":
                    probs = torch.softmax(dr_out, dim=1)[0]
                    conf_tensor, grade_tensor = probs.max(dim=0)
                    predicted_grade = int(grade_tensor.item())
                    confidence = float(conf_tensor.item())
                    class_probabilities = {
                        str(i): round(float(probs[i].item()), 4) for i in range(5)
                    }
                    coral_probabilities = None
                    cam_target = predicted_grade
                else:
                    predicted_grade, coral_probs = coral_decode(dr_out)
                    coral_values = coral_probs[0]
                    # Same confidence rule as the notebook inference function.
                    confidence = float(coral_values.max().item())
                    class_probabilities = None
                    coral_probabilities = {
                        f"grade_above_{i}": round(float(coral_values[i].item()), 4)
                        for i in range(coral_values.shape[0])
                    }
                    cam_target = int(dr_out[0].argmax().item())

            gradcam_available = True
            try:
                cam = self.cams[model_id](input_tensor, cam_target)
                cam_resized = cv2.resize(cam, (image_rgb.shape[1], image_rgb.shape[0]))
                heatmap_bgr = cv2.applyColorMap(
                    np.uint8(255 * cam_resized), cv2.COLORMAP_JET
                )
                heatmap = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
                overlay = cv2.addWeighted(image_rgb, 0.6, heatmap, 0.4, 0)
            except Exception:
                gradcam_available = False
                overlay = image_rgb
                heatmap = None
            finally:
                model.zero_grad(set_to_none=True)

        if confidence < conf_threshold:
            decision = "ABSTAIN"
            final_grade = None
            recommendation = "Specialist review recommended (low confidence)"
        else:
            decision = "PREDICT"
            final_grade = predicted_grade
            recommendation = recommendation_for(predicted_grade)

        other_flag = other_prob > other_threshold

        result = {
            "model": model_id,
            "model_label": spec["label"],
            "architecture": spec["architecture"],
            "input_size": spec["input_size"],
            "filename": filename,
            "decision": decision,
            "dr_grade": final_grade,
            "dr_grade_label": GRADE_LABELS[final_grade] if final_grade is not None else None,
            "predicted_grade": predicted_grade,
            "predicted_grade_label": GRADE_LABELS[predicted_grade],
            "confidence": round(confidence, 4),
            "confidence_threshold": conf_threshold,
            "class_probabilities": class_probabilities,
            "coral_threshold_probabilities": coral_probabilities,
            "other_abnormality_prob": round(other_prob, 4),
            "other_abnormality_threshold": other_threshold,
            "other_abnormality_flag": other_flag,
            "recommendation": recommendation,
            "image_quality": quality,
            "gradcam_available": gradcam_available,
            "disclaimer": DISCLAIMER,
        }

        if include_images:
            result["original_image"] = encode_png(_fit_for_display(image_rgb))
            result["gradcam_overlay"] = encode_png(_fit_for_display(overlay))
            result["heatmap"] = encode_png(_fit_for_display(heatmap)) if heatmap is not None else None

        return result
