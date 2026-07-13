"""
Device auto-detection module
-----------------------------
Automatically identifies laptop vs workstation, detects usable GPU(s),
and returns a ready-to-use torch.device.  Prints a full environment
summary on first invocation.

Environment variables:
    FORCE_DEVICE        : force device selection (cuda, cuda:0, cpu)
    CUDA_VISIBLE_DEVICES: standard CUDA GPU filter (respected by PyTorch)
    MACHINE_TYPE        : force machine type (laptop, workstation, auto)
    GPU_MIN_FREE_MB     : minimum *free* GPU memory in MB (default 2048)
    KNOWN_WORKSTATIONS  : comma-separated hostname list of workstations

Usage:
    from device_config import get_device, get_num_workers, print_env_info
    device = get_device()            # -> torch.device('cuda') or torch.device('cpu')
    loader = DataLoader(..., num_workers=get_num_workers())
"""

import os
import sys
import platform
import socket
import re

import torch

# ---------------------------------------------------------------------------
# cached state (populated by init_device)
# ---------------------------------------------------------------------------
_device_str = None      # e.g. 'cuda', 'cuda:0', 'cpu'
_device_obj = None      # torch.device object
_num_workers = None
_machine_type = None
_env_info = None
_init_done = False


# ===================================================================
#  Detection helpers
# ===================================================================

def _check_battery():
    """Return True if the system has a battery (strong laptop indicator)."""
    # psutil (cross-platform)
    try:
        import psutil
        bat = psutil.sensors_battery()
        if bat is not None:
            return True
    except Exception:
        pass

    # Windows fallback – wmic
    if sys.platform == 'win32':
        try:
            import subprocess
            r = subprocess.run(
                ['wmic', 'path', 'Win32_Battery', 'get', 'BatteryStatus'],
                capture_output=True, text=True, timeout=5
            )
            if 'BatteryStatus' in r.stdout and len(r.stdout.strip().split('\n')) > 1:
                return True
        except Exception:
            pass

    # Linux fallback – /sys/class/power_supply
    if sys.platform == 'linux':
        for name in ['BAT0', 'BAT1', 'BAT2']:
            if os.path.exists(f'/sys/class/power_supply/{name}'):
                return True

    return False


def _check_cpu_mobile():
    """Heuristic: does the CPU model name look like a mobile part?"""
    try:
        proc = platform.processor().lower()
        # Intel mobile: i3/i5/i7/i9-XXXXU/H/P/Y  e.g. i7-13700H
        if re.search(r'i\d-\d{4,5}[uhpyg]', proc):
            return True
        # AMD mobile: Ryzen X XXXXU/HS/HX
        if re.search(r'ryzen.*\d{4}[uh]s?', proc):
            return True
    except Exception:
        pass
    return False


def _check_known_workstation():
    """Check hostname against known-workstation patterns and env list."""
    try:
        host = socket.gethostname().lower()
    except Exception:
        return False

    # user-supplied list via env
    extra = os.environ.get('KNOWN_WORKSTATIONS', '')
    extra_list = [s.strip().lower() for s in extra.split(',') if s.strip()]
    if host in extra_list:
        return True

    # common workstation / server hostname keywords
    kw = ['workstation', 'ws-', '-ws', 'server', 'node', 'rig',
          'dgx', 'hpc', 'gpu-srv', 'compute', 'tower', 'desktop']
    return any(k in host for k in kw)


def _detect_machine_type():
    """Return 'laptop', 'workstation', or 'unknown'."""
    env_type = os.environ.get('MACHINE_TYPE', 'auto').strip().lower()
    if env_type in ('laptop', 'workstation'):
        return env_type

    has_bat = _check_battery()
    gpu_mobile = False
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_properties(0).name.lower()
            gpu_mobile = 'laptop' in gpu_name or 'mobile' in gpu_name
        except Exception:
            pass
    cpu_mobile = _check_cpu_mobile()
    known_ws = _check_known_workstation()

    if known_ws:
        return 'workstation'
    if has_bat or (gpu_mobile or cpu_mobile):
        return 'laptop'
    return 'workstation'   # safe default for headless / server


# ===================================================================
#  GPU / CUDA detection
# ===================================================================

def _cuda_visible_is_disabled():
    """Return True if CUDA_VISIBLE_DEVICES explicitly disables all GPUs."""
    v = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if v == '':
        return False   # unset → PyTorch sees all GPUs
    if v in ('-1', '""', "''"):
        return True    # explicitly disabled
    # if set to a valid list, PyTorch will handle it – not disabled
    return False


def _cuda_functional_test(device_index=0):
    """
    Actually allocate a small tensor on the GPU to verify CUDA is functional.
    Returns True on success, False on any error.
    """
    try:
        t = torch.zeros(1, device=f'cuda:{device_index}')
        del t
        torch.cuda.synchronize(device_index)
        return True
    except Exception:
        return False


def _get_gpu_memory_info(device_index=0):
    """
    Return (free_mb, total_mb) for the given GPU.
    Uses torch.cuda.mem_get_info (PyTorch >= 1.8) and falls back
    to total-only via get_device_properties.
    """
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        return free_bytes / (1024 ** 2), total_bytes / (1024 ** 2)
    except (AttributeError, RuntimeError):
        # fallback: total memory only
        try:
            props = torch.cuda.get_device_properties(device_index)
            return None, props.total_memory / (1024 ** 2)
        except Exception:
            return None, None


def _detect_device(min_free_mb=2048):
    """
    Determine the best available device string.
    Returns one of: 'cpu', 'cuda', 'cuda:N'
    """
    # --- 1) explicit override ---
    force = os.environ.get('FORCE_DEVICE', '').strip().lower()
    if force:
        resolved = force if (force == 'cpu' or force.startswith('cuda')) else 'cuda'
        # If user forced CPU, honour it immediately
        if resolved == 'cpu':
            return 'cpu'
        # If user forced CUDA, verify it works
        if resolved.startswith('cuda'):
            idx = 0 if resolved == 'cuda' else int(resolved.split(':')[1])
            if torch.cuda.is_available() and _cuda_functional_test(idx):
                return resolved
            print(f"[device_config] FORCE_DEVICE={force} but CUDA not functional; "
                  f"falling back to CPU")
            return 'cpu'

    # --- 2) CUDA_VISIBLE_DEVICES check ---
    if _cuda_visible_is_disabled():
        print("[device_config] CUDA_VISIBLE_DEVICES disables all GPUs; using CPU")
        return 'cpu'

    # --- 3) basic CUDA availability ---
    if not torch.cuda.is_available():
        return 'cpu'

    n_gpu = torch.cuda.device_count()
    if n_gpu == 0:
        print("[device_config] torch.cuda.is_available()=True but device_count()=0; "
              "using CPU")
        return 'cpu'

    # --- 4) try each GPU: check free memory + functional test ---
    best = None
    for i in range(n_gpu):
        free_mb, total_mb = _get_gpu_memory_info(i)

        # skip GPUs with insufficient total memory
        if total_mb is not None and total_mb < min_free_mb:
            continue

        # prefer GPUs with enough free memory
        if free_mb is not None and free_mb < min_free_mb:
            print(f"[device_config] GPU[{i}] has {free_mb:.0f} MB free "
                  f"(need {min_free_mb} MB); skipping")
            continue

        # functional test: actually allocate a tensor
        if _cuda_functional_test(i):
            best = i
            break
        else:
            print(f"[device_config] GPU[{i}] functional test FAILED; skipping")

    if best is not None:
        return 'cuda' if best == 0 else f'cuda:{best}'

    # --- 5) nothing usable ---
    print(f"[device_config] No GPU with >= {min_free_mb} MB free memory; "
          f"falling back to CPU")
    return 'cpu'


def _detect_num_workers():
    """Return a safe num_workers value for DataLoader."""
    if sys.platform == 'win32':
        return 0                     # Windows: spawn overhead is punishing
    # Linux / macOS: safe default
    cpu_count = os.cpu_count() or 4
    return min(4, cpu_count)


# ===================================================================
#  Environment summary
# ===================================================================

def _build_env_info(device_str, machine_type):
    lines = []
    lines.append("=" * 60)
    lines.append("  Environment Detection Summary")
    lines.append("=" * 60)
    lines.append(f"  Hostname       : {socket.gethostname()}")
    lines.append(f"  OS             : {platform.system()} {platform.release()}")
    lines.append(f"  Machine Type   : {machine_type.upper()}")
    lines.append(f"  Python         : {sys.version.split()[0]}")
    lines.append(f"  PyTorch        : {torch.__version__}")

    # CUDA detail
    lines.append(f"  CUDA available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        lines.append(f"  PyTorch CUDA   : {torch.version.cuda}")
        try:
            lines.append(f"  cuDNN version  : {torch.backends.cudnn.version()}")
        except Exception:
            pass
        n_gpu = torch.cuda.device_count()
        lines.append(f"  GPU count      : {n_gpu}")
        for i in range(n_gpu):
            props = torch.cuda.get_device_properties(i)
            total_gb = props.total_memory / (1024 ** 3)
            free_mb, _ = _get_gpu_memory_info(i)
            free_str = f" {free_mb:.0f} MB free," if free_mb is not None else ""
            lines.append(f"  GPU[{i}]         : {props.name} "
                         f"({free_str}{total_gb:.1f} GB total)")
    else:
        lines.append(f"  PyTorch CUDA   : {torch.version.cuda if hasattr(torch.version, 'cuda') else 'N/A'}")

    lines.append(f"  Using device   : {device_str}")
    lines.append(f"  num_workers    : {_detect_num_workers()}")
    lines.append(f"  Env overrides  :")
    lines.append(f"    FORCE_DEVICE     = {os.environ.get('FORCE_DEVICE', '(not set)')}")
    lines.append(f"    CUDA_VISIBLE_... = {os.environ.get('CUDA_VISIBLE_DEVICES', '(not set)')}")
    lines.append(f"    MACHINE_TYPE     = {os.environ.get('MACHINE_TYPE', '(not set)')}")
    lines.append(f"    GPU_MIN_FREE_MB  = {os.environ.get('GPU_MIN_FREE_MB', '(not set, default 2048)')}")
    lines.append("=" * 60)
    return "\n".join(lines)


# ===================================================================
#  Public API
# ===================================================================

def init_device(print_info=True):
    """
    Run detection once (idempotent – subsequent calls return cached values).

    Returns (device_str, machine_type).
    """
    global _device_str, _device_obj, _machine_type, _num_workers, _env_info, _init_done

    if _init_done:
        return _device_str, _machine_type

    min_free_mb = int(os.environ.get('GPU_MIN_FREE_MB', '2048'))
    _machine_type = _detect_machine_type()
    _device_str = _detect_device(min_free_mb=min_free_mb)
    _device_obj = torch.device(_device_str)
    _num_workers = _detect_num_workers()
    _env_info = _build_env_info(_device_str, _machine_type)
    _init_done = True

    if print_info:
        print(_env_info)

    return _device_str, _machine_type


def get_device():
    """
    Return the detected torch.device object (e.g. torch.device('cuda')).

    Usage:
        device = get_device()
        model = Model().to(device)
        x = x.to(device)
    """
    init_device(print_info=True)
    return _device_obj


def get_device_str():
    """Return device as a string: 'cuda', 'cuda:0', 'cpu'."""
    init_device(print_info=False)
    return _device_str


def get_num_workers():
    """Return recommended num_workers for DataLoader."""
    init_device(print_info=False)
    return _num_workers


def get_machine_type():
    """Return 'laptop', 'workstation', or 'unknown'."""
    init_device(print_info=False)
    return _machine_type


def print_env_info():
    """Re-print the environment summary (for debugging)."""
    global _env_info
    if _env_info:
        print(_env_info)
    else:
        init_device(print_info=True)
