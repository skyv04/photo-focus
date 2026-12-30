"""Run the verified restoration weights through NCNN on a hardware Vulkan device."""

import io
import struct
from functools import partial

import ncnn
import numpy as np
import torch

from defocus import USRNet
from restore import Restormer


def backend(network):
    """The GPU version of a restoration network, bound to a hardware device."""
    if getattr(ncnn, "__version__", None) != "1.0.20261020" or not hasattr(ncnn, "get_gpu_count"):
        raise ValueError("Use the pinned Vulkan build of ncnn from requirements-termux.txt.")
    for index in range(ncnn.get_gpu_count()):
        if ncnn.get_gpu_info(index).type() in (0, 1):  # Discrete or integrated, never a software device.
            return partial({Restormer: VulkanRestormer, USRNet: VulkanUSRNet}[network], index=index)
    raise ValueError("No hardware Vulkan GPU found. Check the Vulkan driver or omit --vulkan.")


class Graph:
    """Build NCNN's layer list in memory and run it on one Vulkan device."""

    def compile(self, index, winograd=False, on_cpu=()):
        self.lines = []
        self.blobs = 0
        self.data = io.BytesIO()
        self.input = self.op("Input")
        self.output = self.network(self.input)
        del self.weights

        self.net = net = ncnn.Net()
        net.opt.num_threads = 2
        net.opt.use_vulkan_compute = True
        net.set_vulkan_device(index)
        # The default device pool would retain the tile workspace throughout
        # full-resolution grading. Keep its lifetime tied to this model instead.
        device = net.vulkan_device()
        self.workspace = ncnn.VkBlobAllocator(device)
        self.staging = ncnn.VkStagingAllocator(device)
        self.tile_shape = None
        net.opt.blob_vkallocator = self.workspace
        net.opt.workspace_vkallocator = self.workspace
        net.opt.staging_vkallocator = self.staging
        net.opt.use_fp16_arithmetic = False
        net.opt.use_fp16_packed = False
        net.opt.use_fp16_storage = False
        net.opt.use_winograd_convolution = winograd
        # Only tiny images use this variant, but it would hold all weights in memory once more.
        net.opt.use_winograd23_convolution = False
        params = f"7767517\n{len(self.lines)} {self.blobs}\n" + "\n".join(self.lines) + "\n"
        if net.load_param_mem(params) or not net.opt.use_vulkan_compute:
            raise RuntimeError("Could not initialize the Vulkan restoration network.")
        if any(not layer.support_vulkan and layer.type not in on_cpu for layer in net.layers()):
            raise RuntimeError("Missing Vulkan support for a restoration layer.")
        net.load_model_mem(self.data.getvalue())
        del self.data, self.lines

    def op(self, kind, *inputs, params="", count=1):
        outputs = [f"b{i}" for i in range(self.blobs, self.blobs + count)]
        self.blobs += count
        fields = [kind, f"l{len(self.lines)}", str(len(inputs)), str(count), *inputs, *outputs, params]
        self.lines.append(" ".join(fields).rstrip())
        return outputs[0] if count == 1 else outputs

    def release(self):
        self.workspace.clear()
        self.staging.clear()

    def run(self, planes):
        if self.tile_shape != planes.shape:
            self.release()
            self.tile_shape = planes.shape
        with self.net.create_extractor() as run:
            if run.input(self.input, ncnn.Mat(planes)):
                raise RuntimeError("Could not upload the restoration patch.")
            status, result = run.extract(self.output)
            if status or result.empty() or result.numpy().shape != (3, *planes.shape[1:]):
                raise RuntimeError("Vulkan restoration failed. No valid patch returned.")
            return result.numpy().copy()


class VulkanRestormer(Graph, Restormer):
    """The same encoder, skips and decoder as the PyTorch Restormer."""

    def __init__(self, path, index):
        self.weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["params"]
        self.compile(index, on_cpu=("MatMul",))
        print(f"Restormer: Vulkan on {ncnn.get_gpu_info(index).device_name()}, CPU attention products.",
              flush=True)

    def conv(self, x, name):
        kernel = self.weights[name + ".weight"]
        channels, inputs, k, _ = kernel.shape
        params = f"0={channels} 1={k} 4={k // 2} 6={kernel.numel()}"
        self.data.write(bytes(4))  # NCNN convolution weight tag: float32.
        self.data.write(kernel.numpy().tobytes())
        if inputs == 1:
            return self.op("ConvolutionDepthWise", x, params=f"{params} 7={channels}")
        return self.op("Convolution", x, params=params)

    def norm(self, x, name):
        scale = self.weights[name + ".body.weight"]
        self.data.write(scale.numpy().tobytes())
        self.data.write(self.weights[name + ".body.bias"].numpy().tobytes())
        # NCNN normalizes along width; exchange width and channels on both sides.
        x = self.op("Permute", x, params="0=5")
        x = self.op("LayerNorm", x, params=f"0={len(scale)} 1=1e-5 2=1")
        return self.op("Permute", x, params="0=5")

    def attention(self, x, name):
        temp = self.weights[name + "temperature"]
        channels = self.weights[name + "qkv.weight"].size(1)
        x = self.conv(self.conv(x, name + "qkv"), name + "qkv_dwconv")
        q, k, v = self.op("Slice", x, params="-23300=3,-233,-233,-233 1=0", count=3)

        def heads(tensor, normalize):
            if normalize:
                self.data.write(struct.pack("<f", 1.0))
                tensor = self.op("Normalize", tensor, params="0=1 1=1 2=1e-12 3=1 4=0 9=1")
            return self.op("Reshape", tensor, params=f"0=-1 1={channels // len(temp)} 2={len(temp)}")

        # Batched MatMul keeps the long spatial dot products on the CPU. A Vulkan
        # GEMM per head leaves most of the Adreno idle for these narrow matrices.
        scores = self.op("MatMul", heads(q, True), heads(k, True), params="0=1")
        self.data.write(temp.numpy().tobytes())
        scores = self.op("Scale", scores, params=f"0={len(temp)}")
        scores = self.op("Softmax", scores, params="0=2 1=1")
        attended = self.op("MatMul", scores, heads(v, False))
        shape = f'6="round(sqrt(0w)),round(sqrt(0w)),{channels}"'
        return self.conv(self.op("Reshape", attended, params=shape), name + "project_out")

    def stage(self, x, name, count):
        for i in range(count):
            prefix = f"{name}.{i}."
            x, skip = self.op("Split", x, count=2)
            x = self.attention(self.norm(x, prefix + "norm1"), prefix + "attn.")
            x = self.op("BinaryOp", skip, x, params="0=0")
            x, skip = self.op("Split", x, count=2)
            x = self.conv(self.norm(x, prefix + "norm2"), prefix + "ffn.project_in")
            x = self.conv(x, prefix + "ffn.dwconv")
            a, b = self.op("Slice", x, params="-23300=2,-233,-233 1=0", count=2)
            gated = self.op("BinaryOp", self.op("GELU", a), b, params="0=2")
            x = self.op("BinaryOp", skip, self.conv(gated, prefix + "ffn.project_out"), params="0=0")
        return x

    def down(self, x, name):
        x, skip = self.op("Split", x, count=2)
        return self.op("Reorg", self.conv(x, name), params="0=2 1=0"), skip

    def up(self, x, skip, name):
        x = self.op("PixelShuffle", self.conv(x, name), params="0=2 1=0")
        return self.op("Concat", x, skip, params="0=0")

    def predict(self, source):
        return self.run(np.ascontiguousarray(source.transpose(2, 0, 1))).transpose(1, 2, 0)


class VulkanUSRNet(Graph, USRNet):
    """The same cleaning network as the PyTorch USRNet, entirely on the GPU."""

    def __init__(self, path, index):
        self.index = index
        super().__init__(path)

    def build(self):
        # The GPU does the heavy work; more CPU threads only compete with its driver.
        torch.set_num_threads(2)
        self.compile(self.index, winograd=True)
        print(f"USRNet: Vulkan on {ncnn.get_gpu_info(self.index).device_name()}.", flush=True)

    def write(self, weight):
        self.data.write(bytes(4))  # NCNN convolution weight tag: float32.
        self.data.write(weight.contiguous().numpy().tobytes())

    def conv(self, x, name, stride=1):
        kernel = self.weights[name + ".weight"]
        self.write(kernel)
        channels, _, k, _ = kernel.shape
        padding = k // 2 if stride == 1 else 0
        return self.op("Convolution", x, params=f"0={channels} 1={k} 3={stride} 4={padding} 6={kernel.numel()}")

    def up(self, x, name):
        kernel = self.weights[name + ".weight"]
        self.write(kernel.permute(1, 0, 2, 3))
        return self.op("Deconvolution", x, params=f"0={kernel.shape[1]} 1=2 3=2 6={kernel.numel()}")

    def add(self, x, skip):
        return self.op("BinaryOp", x, skip, params="0=0")

    def fork(self, x):
        return self.op("Split", x, count=2)

    def relu(self, x):
        return self.op("ReLU", x)

    def predict(self, planes):
        return self.run(np.ascontiguousarray(planes))
