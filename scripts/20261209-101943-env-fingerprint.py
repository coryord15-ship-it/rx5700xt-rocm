# env-fingerprint.py — READ-ONLY environment fingerprint for the
# RX 5700 XT project record (Dec 9, 2026). Stdlib only. No writes,
# no LM Studio interaction. Prints: Windows version, AMD display
# driver version(s), GPU names, GPU clocks/power via any available
# read-only route, system RAM speed, and the full contents of the
# INT8 probe results JSON (for the project record).
import json
import os
import platform
import subprocess
import sys

print("PROGRESS label=fingerprint done=0 total=5 value=start", flush=True)


def section(title):
    print(f"\n=== {title} ===", flush=True)


def run_quiet(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:
        return f"<unavailable: {e}>"


# --- 1. Windows version -------------------------------------------------
section("WINDOWS")
print("platform:", platform.platform())
try:
    print("win32_ver:", platform.win32_ver())
except Exception as e:
    print("win32_ver failed:", e)
try:
    import winreg
    k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                       r"SOFTWARE\Microsoft\Windows NT\CurrentVersion")
    for name in ("ProductName", "DisplayVersion", "CurrentBuildNumber",
                 "UBR"):
        try:
            print(f"registry {name}:", winreg.QueryValueEx(k, name)[0])
        except Exception:
            pass
    winreg.CloseKey(k)
except Exception as e:
    print("registry Windows version failed:", e)
print("PROGRESS label=fingerprint done=1 total=5 value=windows", flush=True)

# --- 2. Display adapters + driver versions (registry class keys) --------
section("DISPLAY ADAPTERS (registry)")
try:
    import winreg
    base = winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE,
        r"SYSTEM\CurrentControlSet\Control\Class"
        r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    i = 0
    while True:
        try:
            sub = winreg.EnumKey(base, i)
        except OSError:
            break
        i += 1
        try:
            sk = winreg.OpenKey(base, sub)
            desc = winreg.QueryValueEx(sk, "DriverDesc")[0]
            ver = winreg.QueryValueEx(sk, "DriverVersion")[0]
            try:
                date = winreg.QueryValueEx(sk, "DriverDate")[0]
            except Exception:
                date = "?"
            print(f"adapter[{sub}]: {desc} | driver {ver} | date {date}")
            winreg.CloseKey(sk)
        except Exception:
            continue
    winreg.CloseKey(base)
except Exception as e:
    print("registry adapter scan failed:", e)

try:
    import winreg
    k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\AMD\CN")
    try:
        print("RadeonSoftwareVersion:",
              winreg.QueryValueEx(k, "RadeonSoftwareVersion")[0])
    except Exception:
        pass
    winreg.CloseKey(k)
except Exception:
    pass
print("PROGRESS label=fingerprint done=2 total=5 value=driver", flush=True)

# --- 3. GPU names / driver / clocks via CIM + AMD SMI -------------------
section("GPU (PowerShell CIM Win32_VideoController)")
ps = ("Get-CimInstance Win32_VideoController | Select-Object Name,"
      "DriverVersion,AdapterRAM,VideoProcessor | Format-List")
print(run_quiet(["powershell", "-NoProfile", "-Command", ps]).strip())

section("GPU CLOCKS/POWER (amd-smi / rocm-smi if present)")
found_smi = False
candidates = []
for root in (r"D:\YourProject\gpu-driver-research\windows\gfx1010-test"
             r"\venv-gfx1010",
             r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"):
    for rel in (r"Lib\site-packages\_rocm_sdk_core\bin\amdsmi.exe",
                r"Lib\site-packages\_rocm_sdk_core\bin\rocm-smi.exe",
                r"Scripts\amdsmi.exe", r"Scripts\rocm-smi.exe"):
        p = os.path.join(root, rel)
        if os.path.exists(p):
            candidates.append(p)
for exe in candidates:
    found_smi = True
    print(f"--- {exe} showclocks / metric ---")
    print(run_quiet([exe, "showclocks"], timeout=60).strip()[:2000])
    print(run_quiet([exe, "metric"], timeout=60).strip()[:3000])
if not found_smi:
    print("no amdsmi/rocm-smi executable found in the project venvs")
# Try the venv python amdsmi module as a second route.
for py in (r"D:\YourProject\gpu-driver-research\windows\gfx1010-test"
           r"\venv-gfx1010\Scripts\python.exe",
           r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"
           r"\Scripts\python.exe"):
    if not os.path.exists(py):
        continue
    code = (
        "import json\n"
        "try:\n"
        "    import amdsmi\n"
        "    amdsmi.amdsmi_init()\n"
        "    out=[]\n"
        "    for h in amdsmi.amdsmi_get_processor_handles():\n"
        "        d={'name': str(amdsmi.amdsmi_get_gpu_device_name(h))}\n"
        "        try:\n"
        "            c=amdsmi.amdsmi_get_clock_info(h, amdsmi.AMDSMI_CLK_TYPE_GFX)\n"
        "            d['gfx_clock_mhz']=c.get('cur_clk')\n"
        "        except Exception as e:\n"
        "            d['gfx_clock']='?'\n"
        "        try:\n"
        "            d['power_w']=amdsmi.amdsmi_get_power_info(h).get('current_socket_power')\n"
        "        except Exception:\n"
        "            d['power_w']='?'\n"
        "        out.append(d)\n"
        "    print('AMDSMI_JSON', json.dumps(out))\n"
        "    amdsmi.amdsmi_shut_down()\n"
        "except Exception as e:\n"
        "    print('AMDSMI_UNAVAILABLE', repr(e))\n")
    out = run_quiet([py, "-c", code], timeout=90).strip()
    print(f"--- amdsmi via {py} ---")
    print(out[:3000])
print("PROGRESS label=fingerprint done=3 total=5 value=gpu", flush=True)

# --- 4. System RAM -------------------------------------------------------
section("SYSTEM RAM (PowerShell CIM Win32_PhysicalMemory)")
ps = ("Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,"
      "Speed,ConfiguredClockSpeed,Manufacturer,PartNumber | Format-List")
print(run_quiet(["powershell", "-NoProfile", "-Command", ps]).strip())
print("PROGRESS label=fingerprint done=4 total=5 value=ram", flush=True)

# --- 5. INT8 probe results JSON ------------------------------------------
section("INT8 RESULTS JSON")
p = (r"D:\YourProject\gpu-driver-research\windows\gfx1010-test"
     r"\run-int8-20261209-100250\int8-probe-results.json")
print("path:", p)
try:
    with open(p, "r", encoding="utf-8") as f:
        data = f.read()
    print("INT8_JSON_BEGIN")
    print(data)
    print("INT8_JSON_END")
except Exception as e:
    print("INT8 JSON unavailable:", e)
print("PROGRESS label=fingerprint done=5 total=5 value=done", flush=True)
print("\n=== ENV FINGERPRINT DONE ===")
