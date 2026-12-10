# ram-measure-probe: diagnose why the iGPU test's START
# gate reported "free RAM: MEASUREMENT FAILED".
# Read-only. Calls GlobalMemoryStatusEx three ways --
# exactly as the harness does, with argtypes/restype set,
# and with use_last_error -- plus a PowerShell CIM
# cross-check. Prints everything; the pattern of
# pass/fail IS the diagnosis.
import ctypes
import subprocess
import sys
import time


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual",
                 ctypes.c_ulonglong)]


def attempt(label, fn):
    try:
        print("%s: %r" % (label, fn()), flush=True)
    except Exception as e:
        print("%s: EXCEPTION %r" % (label, e), flush=True)


def as_harness():
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(
        ctypes.byref(st))
    return (ok, st.ullAvailPhys if ok else None)


def with_argtypes():
    f = ctypes.windll.kernel32.GlobalMemoryStatusEx
    f.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
    f.restype = ctypes.c_int
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ok = f(ctypes.byref(st))
    return (ok, st.ullAvailPhys if ok else None)


def with_last_error():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    f = k32.GlobalMemoryStatusEx
    f.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
    f.restype = ctypes.c_int
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.set_last_error(0)
    ok = f(ctypes.byref(st))
    err = ctypes.get_last_error()
    return (ok, err, st.ullAvailPhys if ok else None)


def via_powershell():
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem)"
         ".FreePhysicalMemory"],
        capture_output=True, text=True, timeout=60)
    return (out.returncode, out.stdout.strip())


def main():
    print("python: %s" % sys.version, flush=True)
    print("struct size: %d" % ctypes.sizeof(MEMORYSTATUSEX),
          flush=True)
    for i in range(3):
        attempt("harness-style try %d" % i, as_harness)
        time.sleep(1)
    attempt("argtypes", with_argtypes)
    attempt("last_error", with_last_error)
    attempt("powershell CIM", via_powershell)
    print("probe done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
