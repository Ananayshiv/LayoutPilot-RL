"""Windows slows windowless processes on battery (EcoQoS). This opts one process out. No-op elsewhere."""
import ctypes
import os
import sys


def full_speed(pid=None):
    if os.name != "nt":
        return False

    class State(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = ctypes.c_void_p
    h = ctypes.c_void_p(k.OpenProcess(0x0200, False, pid or os.getpid()))     # PROCESS_SET_INFORMATION
    s = State(1, 0x1 | 0x4, 0)                                                # execution speed, timer resolution: off
    ok = k.SetProcessInformation(h, 4, ctypes.byref(s), ctypes.sizeof(s))     # ProcessPowerThrottling
    k.CloseHandle(h)
    return bool(ok)


if __name__ == "__main__":
    print(full_speed(int(sys.argv[1]) if len(sys.argv) > 1 else None))
