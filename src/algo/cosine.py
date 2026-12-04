"""Cosine matrices on CUDA when available; CPU output for SciPy assignment."""
import logging
import torch

log = logging.getLogger(__name__)


class CosineComputer:
    def __init__(self, device="auto"):
        self.automatic = str(device) == "auto"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        ) if self.automatic else torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Alignment device must be auto, cpu or cuda[:index]")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; use auto or cpu")
        self.used_devices = set()
        log.info("Cosine matrix device: %s", self.device)

    @staticmethod
    def _compute(a, b, device):
        with torch.inference_mode():
            a = a.detach().to(device=device, dtype=torch.float32)
            b = b.detach().to(device=device, dtype=torch.float32)
            a = torch.nn.functional.normalize(a, dim=1, eps=1e-12)
            b = torch.nn.functional.normalize(b, dim=1, eps=1e-12)
            return (a @ b.T).cpu()

    def __call__(self, a, b):
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
            raise ValueError("Expected two matrices with equal embedding dimensions")
        # Do not retain CUDA exception frames/tensors while retrying on CPU.
        try:
            result = self._compute(a, b, self.device)
        except torch.cuda.OutOfMemoryError:
            if not self.automatic or self.device.type != "cuda":
                raise
            log.warning("CUDA memory exhausted: remaining cosine matrices use CPU")
        else:
            self.used_devices.add(str(self.device))
            return result
        self.device = torch.device("cpu")
        result = self._compute(a, b, self.device)
        self.used_devices.add("cpu")
        return result
