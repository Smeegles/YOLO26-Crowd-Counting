# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 01:26:48 2026

@author: Kyle D Dattoo
"""

import sys
import torch
import torchvision
import ultralytics
import cv2
import spyder_kernels
import IPython

print("=" * 50)
print("YOLO26 ENVIRONMENT VERIFICATION")
print("=" * 50)

print("\nPython environment:")
print("Executable:", sys.executable)
print("Python version:", sys.version.split()[0])

print("\nInstalled libraries:")
print("Spyder kernels:", spyder_kernels.__version__)
print("IPython:", IPython.__version__)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Ultralytics:", ultralytics.__version__)
print("OpenCV:", cv2.__version__)

print("\nGPU information:")
print("CUDA available:", torch.cuda.is_available())
print("CUDA runtime:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    vram = torch.cuda.get_device_properties(0).total_memory
    print(f"Total VRAM: {vram / 1024**3:.2f} GiB")

    x = torch.tensor([1., 2., 3.], device="cuda")
    y = x ** 2

    print("\nGPU computation:")
    print("Input:", x)
    print("Result:", y)
    print("Device:", y.device)

else:
    print("WARNING: GPU acceleration is unavailable.")

print("\n" + "=" * 50)