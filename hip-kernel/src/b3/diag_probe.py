
import ctypes, os
import torch
print("DEV", torch.cuda.get_device_name(0), flush=True)
x = torch.zeros(8, 8, device="cuda")  # force torch CUDA/rocBLAS init paths
maps = open("/proc/self/maps").read()
libs = sorted({ln.split()[-1] for ln in maps.splitlines() if "rocblas" in ln or "hipblas" in ln})
for l in libs: print("LOADED", l, flush=True)
lib = ctypes.CDLL("/home/user/hip-kernel/b3/libb8x2.so")
lib.carrier_create.restype = ctypes.c_void_p
lib.carrier_linear.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
lib.carrier_linear.restype = ctypes.c_int
lib.b8x2_sync.restype = ctypes.c_int
hh = lib.carrier_create()
print("HANDLE", bool(hh), flush=True)
Wf = torch.randn(64, 64, device="cuda", dtype=torch.float16)
X = torch.randn(4, 64, device="cuda", dtype=torch.float32)
Y = torch.empty(4, 64, device="cuda", dtype=torch.float32)
print("CALLING carrier_linear tiny", flush=True)
rc = lib.carrier_linear(hh, Wf.data_ptr(), X.data_ptr(), Y.data_ptr(), 4, 64, 64)
print("CARRIER_TINY rc", rc, "sync", lib.b8x2_sync(), flush=True)
print("DIAGDONE", flush=True)
