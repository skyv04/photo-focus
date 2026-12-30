"""Choose where a restoration network runs. A GPU first has to give the same result as the CPU."""

import os

import numpy as np
import torch


def best():
    """The fastest device that this PyTorch build supports here."""
    if torch.cuda.is_available():
        # Full precision and repeatable results. CUDA reads the variable when it starts.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Network:
    """What the PyTorch versions of the restoration networks share. The weights follow the device."""

    device = "cpu"
    precision = {}  # Devices that do not calculate in float32.

    def infer(self, x):
        """Run the network. If the GPU fails, for example for lack of memory, the CPU takes over."""
        while True:
            dtype = self.precision.get(self.device, torch.float32)
            try:
                self.weights = {k: v.to(self.device, dtype) for k, v in self.weights.items()}
                return self.network(x.to(self.device, dtype)).float().cpu()
            except RuntimeError as exc:
                if self.device == "cpu":
                    raise
                reason = str(exc).partition("\n")[0]
                print(f"The GPU failed, so the CPU takes over: {reason}", flush=True)
            self.device = "cpu"

    def release(self):
        """Give back working memory that only a GPU version keeps."""
        if self.device != "cpu":
            getattr(torch, self.device).empty_cache()

    def title(self):
        if self.device == "cuda":
            return f"CUDA on {torch.cuda.get_device_name()}"
        return f"Metal on {torch.backends.mps.get_name()}" if self.device == "mps" else "CPU"


class Loader:
    """Loads a restoration network, by default on the best device. vulkan: its NCNN version instead."""

    def __init__(self, network, vulkan=None):
        self.network, self.vulkan, self.device = network, vulkan, best()

    def __call__(self, path):
        network = self.network(path)
        if self.vulkan or self.device != "cpu":
            network = self.accelerate(network, path)
            self.device = network.device
        print(f"{self.network.__name__}: {network.title()}.", flush=True)
        return network

    def accelerate(self, reference, path):
        """Load the GPU version and compare it with the CPU on a small pattern.

        This is worth two seconds for every photo: NCNN hides an error while it loads the weights,
        and a driver can fail between two photos.
        """
        shape = self.network.SAMPLE
        sample = np.float32(0.5 + 0.4 * np.sin(0.37 * np.arange(np.prod(shape)))).reshape(shape)
        network = self.vulkan(path) if self.vulkan else self.network(path, self.device)
        error = np.sqrt(np.mean((network.predict(sample) - reference.predict(sample)) ** 2))
        if error < 0.01:  # Half precision stays near 0.001, a broken driver far above.
            return network
        if self.vulkan:
            raise RuntimeError("Vulkan gives wrong results here. Update the GPU driver or omit --vulkan.")
        print(f"{network.title()} gives wrong results here, so the CPU takes over.", flush=True)
        return reference
