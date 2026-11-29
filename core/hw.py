"""Hardware helpers shared by both backends (no torch import here)."""
import os


def mem_available():
    """Bytes of RAM the kernel says are available (MemAvailable)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 4 * 1024 ** 3


def pick_threads():
    """Use only the fast cores on big.LITTLE phones (slow cores stall the
    others at every synchronisation point).  GGUFCHAT_THREADS overrides."""
    env = os.environ.get("GGUFCHAT_THREADS")
    if env:
        return max(1, int(env))
    n = os.cpu_count() or 4
    freqs = []
    for i in range(n):
        try:
            with open("/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq" % i) as f:
                freqs.append(int(f.read().strip()))
        except (OSError, ValueError):
            freqs = []
            break
    if freqs and len(set(freqs)) > 1:
        top = max(freqs)
        fast = sum(1 for f in freqs if f >= 0.7 * top)
        return max(1, min(n, max(fast, 2)))
    return n
