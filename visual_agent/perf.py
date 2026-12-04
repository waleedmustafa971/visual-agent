"""Keep the agent fast when its window is in the background (Windows).

On hybrid Intel CPUs (12th gen+) Windows applies "EcoQoS" power throttling to
background processes and moves them to efficiency cores. For this app that
happens exactly when you switch to the app you want to control (e.g. Paint),
so hand-model time roughly doubled (~21 ms -> ~48 ms measured) and FPS fell.
This opts the process out of execution-speed throttling and raises its
priority one step (ABOVE_NORMAL, not HIGH/REALTIME).
"""
from __future__ import annotations
import logging, platform

log = logging.getLogger("visual_agent")


def boost_process() -> bool:
    if platform.system() != "Windows": return False
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        proc = k32.GetCurrentProcess()
        # ProcessPowerThrottling = 4; EXECUTION_SPEED bit in ControlMask with StateMask 0 = "never throttle"
        state = PROCESS_POWER_THROTTLING_STATE(1, 0x1, 0x0)
        k32.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        ok1 = bool(k32.SetProcessInformation(proc, 4, ctypes.byref(state), ctypes.sizeof(state)))
        k32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        ok2 = bool(k32.SetPriorityClass(proc, 0x8000))  # ABOVE_NORMAL_PRIORITY_CLASS
        log.info("Performance: power throttling off=%s, priority above-normal=%s", ok1, ok2)
        return ok1 or ok2
    except Exception as e:
        log.info("Performance boost unavailable: %s", e)
        return False
