import logging
import os
import platform
import subprocess
import threading

from core.asr_backend import resolve_backend

logger = logging.getLogger(__name__)


def _performance_cores():
    """Performance-core count on Apple Silicon, or None when it can't be read."""
    if platform.system() != "Darwin":
        return None

    try:
        out = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.logicalcpu"],
            capture_output=True, text=True, timeout=2,
        )
        return int(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _default_cpu_threads():
    """Threads for CTranslate2. 0 lets CTranslate2 choose.

    Spreading inference across every core is slower on a big.LITTLE chip: the
    batch ends up waiting on the efficiency cores. Measured on an M3 Pro
    (6 performance + 6 efficiency), 3-minute clip, sequential decode:

        model            4 threads   6 threads   12 threads
        base                 11.0s       11.7s        26.5s
        large-v3-turbo       66.0s       57.1s       101.5s

    So cap at the performance-core count. Override with ASR_CPU_THREADS.
    """
    override = os.environ.get("ASR_CPU_THREADS")
    if override is not None:
        try:
            return max(int(override), 0)
        except ValueError:
            logger.warning("Ignoring invalid ASR_CPU_THREADS=%r", override)

    return _performance_cores() or 0


class ModelManager:
    """Process-wide singleton owning the active ASR backend."""

    _instance = None

    _lock = threading.Lock()

    def __new__(cls):

        with cls._lock:

            if cls._instance is None:

                cls._instance = super().__new__(cls)

                cls._instance._backend = resolve_backend(
                    compute_type=os.environ.get("ASR_COMPUTE_TYPE", "int8"),
                    cpu_threads=_default_cpu_threads(),
                )

        return cls._instance

    @property
    def backend(self):
        return self._backend

    @property
    def backend_kind(self):
        return self._backend.kind

    def get_loaded(self):

        return self._backend.loaded_models()
