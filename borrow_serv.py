#!/usr/bin/env python3
"""
OpenAI-compatible inference on Kaggle (free 2x T4 GPUs) -> public tunnel -> your terminal.

HOW TO USE
  1. Kaggle notebook > right sidebar > Session options:
       - Accelerator: GPU T4 x2
       - Internet: On             (needs a phone-verified Kaggle account)
  2. Paste this ENTIRE file into ONE code cell and run it.
  3. A profile selects both the engine and the model. The launcher prepares the
     engine runtime and the model in parallel, then serves the chosen profile.
  4. When ready it prints the URL and key. Use them on your own computer (for
     example with `/connect <url> <key>` in `borrow`).
  5. The cell keeps running on purpose (it holds the server open). Stop the cell to shut down.

Profiles (drop-in):
  PROFILE = "inkling-mini"   # or "auto" to try every profile that fits VRAM
  Add a Profile to PROFILES below to run any model with any registered engine.
  Profiles can also be supplied as JSON in BORROW_PROFILES_JSON.

Every step stops with a clear error and a log tail if it fails.
"""
import glob, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, tarfile, threading, time
from dataclasses import dataclass
import requests

# ----------------------------- settings you may edit -----------------------------
# Explicit profile selection: a key from PROFILES, or "auto" for VRAM-based order.
PROFILE         = os.environ.get("BORROW_PROFILE", "inkling-mini").strip()
KV_CACHE_QUANT = "q4_0"           # "q4_0", "q8_0", or "f16". q4_0 cuts KV cache by 4x, fitting large context purely in VRAM
THINKING       = True             # Enable reasoning tokens when supported to allow model planning
USE_HF_TRANSFER = True            # False if network blips or hf-transfer hangs mid-download
PORT           = 8080
UA             = {"User-Agent": "curl/8.5.0"}   # Cloudflare can reject python's default user agent


@dataclass(frozen=True)
class Profile:
    """One model, its engine, and the resources it needs. Drop one into PROFILES."""
    engine: str
    model: dict          # engine-specific spec: GGUF repo/quant, or Strata family/model
    ctx: int
    min_vram_gb: float
    description: str = ""
    engine_args: tuple = ()   # extra CLI flags for this profile's engine
    engine_env: tuple = ()    # "KEY=VALUE" pairs for the engine subprocess


# Tried in insertion order (best first). min_vram_gb = total VRAM across all GPUs.
PROFILES = {
    "inkling-mini": Profile("llamacpp", dict(repo="unsloth/Inkling-2-Mini-GGUF", quant="UD-Q4_K_M"),
                            32768, 24, "Inkling 2 Mini GGUF on llama.cpp"),
    "inkling-mini-strata": Profile("strata", dict(family="inkling-2-mini", model="sq-10"),
                                    32768, 24, "Inkling 2 Mini SQ-10 on Strata"),
    "qwen-coder-30b": Profile("llamacpp", dict(repo="unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", quant="Q4_K_M"),
                               65536, 24, "Fast MoE coder, 3B active parameters"),
    "qwen-coder-32b": Profile("llamacpp", dict(repo="unsloth/Qwen2.5-Coder-32B-Instruct-GGUF", quant="Q4_K_M"),
                               65536, 26, "Flagship dense coder"),
    "qwen-27b-q4": Profile("llamacpp", dict(repo="unsloth/Qwen3.8-27B-GGUF", quant="UD-Q4_K_M"),
                            65536, 22, "27B dense at 4-bit"),
    "qwen-coder-14b": Profile("llamacpp", dict(repo="unsloth/Qwen2.5-Coder-14B-Instruct-GGUF", quant="Q4_K_M"),
                               65536, 12, "Dense coder for smaller VRAM"),
    "qwen-9b": Profile("llamacpp", dict(repo="unsloth/Qwen3.5-9B-GGUF", quant="Q4_K_M"),
                        16384, 10, "Small dense model"),
    # Strata variants, sized for Kaggle's 2xT4 (30 GB VRAM + ~31 GB RAM).
    "qwen-flash-coder-strata": Profile("strata", dict(family="coder", model="iq1_m"),
                                       32768, 24, "Qwen3.8-Flash-Next Coder IQ1_M on Strata (T4-validated; ~32 GB RAM)"),
    "qwen-flash-q2-strata": Profile("strata", dict(family="qwen", model="q2_0"),
                                    32768, 24, "Qwen3.8-Flash-Next Q2_0 on Strata (hybrid, ~31 GB RAM)"),
    "qwen-flash-iq2-xs-strata": Profile("strata", dict(family="qwen", model="iq2_xs"),
                                        32768, 24, "Qwen3.8-Flash-Next IQ2_XS on Strata (hybrid, ~31 GB RAM)"),
    "qwen36-35b-strata": Profile("strata", dict(family="qwen36", model="ud-q4_k_xl"),
                                 32768, 24, "Qwen3.6-35B-A3B UD-Q4_K_XL on Strata (~32 GB RAM)"),
    "inkling-mini-sq15-strata": Profile("strata", dict(family="inkling-2-mini", model="sq-15"),
                                        32768, 16, "Inkling 2 Mini SQ-15 on Strata"),
    "inkling-mini-sq20-strata": Profile("strata", dict(family="inkling-2-mini", model="sq-20"),
                                        32768, 24, "Inkling 2 Mini SQ-20 on Strata (both T4s)"),
    # Tuned for 2xT4 (2x16 GB VRAM, ~31 GB RAM): Inkling FP8 KV is 16 KiB/token,
    # so 200K costs ~3.4 GB and 256K ~4.4 GB. Small batches keep the T4 pair stable.
    "inkling-mini-32k": Profile("llamacpp", dict(repo="unsloth/Inkling-2-Mini-GGUF", quant="UD-Q4_K_M"),
                                32768, 24, "Inkling 2 Mini 32K on llama.cpp (speed baseline)",
                                ("-b", "512", "-ub", "128", "-np", "1")),
    "inkling-mini-strata-32k": Profile("strata", dict(family="inkling-2-mini", model="sq-10"),
                                       32768, 24, "Inkling 2 Mini 32K on Strata (speed baseline)",
                                       ("--vision", "off", "--parallel", "1")),
    "inkling-mini-128k": Profile("llamacpp", dict(repo="unsloth/Inkling-2-Mini-GGUF", quant="UD-Q4_K_M"),
                                 131072, 24, "Inkling 2 Mini 128K on llama.cpp",
                                 ("-b", "512", "-ub", "128", "-np", "1")),
    "inkling-mini-200k": Profile("llamacpp", dict(repo="unsloth/Inkling-2-Mini-GGUF", quant="UD-Q4_K_M"),
                                 204800, 24, "Inkling 2 Mini 200K on llama.cpp",
                                 ("-b", "512", "-ub", "128", "-np", "1")),
    "inkling-mini-256k": Profile("llamacpp", dict(repo="unsloth/Inkling-2-Mini-GGUF", quant="UD-Q4_K_M"),
                                 262144, 24, "Inkling 2 Mini 256K on llama.cpp",
                                 ("-b", "256", "-ub", "64", "-np", "1")),
    "inkling-mini-strata-128k": Profile("strata", dict(family="inkling-2-mini", model="sq-10"),
                                        131072, 24, "Inkling 2 Mini SQ-10 128K on Strata",
                                        ("--vision", "off", "--parallel", "1")),
    "inkling-mini-strata-200k": Profile("strata", dict(family="inkling-2-mini", model="sq-10"),
                                        204800, 24, "Inkling 2 Mini SQ-10 200K on Strata",
                                        ("--vision", "off", "--parallel", "1")),
    "inkling-mini-strata-256k": Profile("strata", dict(family="inkling-2-mini", model="sq-10"),
                                        262144, 24, "Inkling 2 Mini SQ-10 256K on Strata",
                                        ("--vision", "off", "--parallel", "1")),
    "inkling-mini-sq15-strata-200k": Profile("strata", dict(family="inkling-2-mini", model="sq-15"),
                                             204800, 16, "Inkling 2 Mini SQ-15 200K on Strata",
                                             ("--vision", "off", "--parallel", "1")),
    "inkling-mini-sq20-strata-200k": Profile("strata", dict(family="inkling-2-mini", model="sq-20"),
                                             204800, 24, "Inkling 2 Mini SQ-20 200K on Strata (both T4s)",
                                             ("--vision", "off", "--parallel", "1")),
    "qwen36-35b-strata-128k": Profile("strata", dict(family="qwen36", model="ud-q4_k_xl"),
                                      131072, 24, "Qwen3.6-35B-A3B 128K on Strata (~5.9 GB KV)",
                                      ("--vision", "off", "--parallel", "1")),
    "qwen-flash-coder-strata-64k": Profile("strata", dict(family="coder", model="iq1_m"),
                                           65536, 24, "Qwen3.8-Flash-Next Coder 64K on Strata",
                                           ("--vision", "off", "--parallel", "1")),
    # Dual-T4 A/B: force both cards and the per-layer split engine; KV stays at Strata's default.
    "inkling-mini-strata-32k-split": Profile("strata", dict(family="inkling-2-mini", model="sq-10"),
                                             32768, 24, "Inkling 2 Mini 32K, split engine (fast baseline)",
                                             ("--gpu", "0,1", "--split-engine", "on",
                                              "--vision", "off", "--parallel", "1")),
    "inkling-mini-strata-200k-split": Profile("strata", dict(family="inkling-2-mini", model="sq-10"),
                                              204800, 24, "Inkling 2 Mini 200K, split engine",
                                              ("--gpu", "0,1", "--split-engine", "on",
                                               "--vision", "off", "--parallel", "1")),
    "qwen36-35b-strata-128k-split": Profile("strata", dict(family="qwen36", model="ud-q4_k_xl"),
                                            131072, 24, "Qwen3.6-35B-A3B 128K, split engine",
                                            ("--gpu", "0,1", "--split-engine", "on",
                                             "--vision", "off", "--parallel", "1")),
    # sm_75 kernels are bitwise-equivalent but opt-in upstream; measure before making them default.
    "inkling-mini-strata-32k-sm75": Profile("strata", dict(family="inkling-2-mini", model="sq-10"),
                                            32768, 24, "Inkling 2 Mini 32K, sm_75 kernels + split engine",
                                            ("--gpu", "0,1", "--split-engine", "on",
                                             "--vision", "off", "--parallel", "1"),
                                            ("STRATA_SM75_PERF=1",)),
    "inkling-mini-strata-200k-sm75": Profile("strata", dict(family="inkling-2-mini", model="sq-10"),
                                             204800, 24, "Inkling 2 Mini 200K, sm_75 kernels + split engine",
                                             ("--gpu", "0,1", "--split-engine", "on",
                                              "--vision", "off", "--parallel", "1"),
                                             ("STRATA_SM75_PERF=1",)),
    "inkling-mini-strata-32k-sm75-nosplit": Profile("strata", dict(family="inkling-2-mini", model="sq-10"),
                                                    32768, 24, "Inkling 2 Mini 32K, sm_75 kernels only",
                                                    ("--vision", "off", "--parallel", "1"),
                                                    ("STRATA_SM75_PERF=1",)),
}


def load_profiles():
    """Merge drop-in profiles from BORROW_PROFILES_JSON into the built-in registry."""
    raw = os.environ.get("BORROW_PROFILES_JSON", "").strip()
    if not raw:
        return PROFILES
    try:
        extra = json.loads(raw)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"BORROW_PROFILES_JSON is not valid JSON: {e}") from None
    if not isinstance(extra, dict):
        raise RuntimeError("BORROW_PROFILES_JSON must be an object of name -> profile.")
    profiles = dict(PROFILES)
    for name, spec in extra.items():
        key = str(name).strip()
        if not key:
            raise RuntimeError("Profile names must be non-empty.")
        if key in PROFILES:
            raise RuntimeError(f"Profile {key!r} would overwrite a built-in; choose another name.")
        if not isinstance(spec, dict):
            raise RuntimeError(f"Profile {key!r} must be an object.")
        engine_name = str(spec.get("engine", "")).strip().lower()
        get_engine(engine_name)   # fail here, not halfway through startup
        model = spec.get("model")
        if not isinstance(model, dict):
            raise RuntimeError(f"Profile {key!r} model must be an object.")
        required = {"repo", "quant"} if engine_name == "llamacpp" else {"family", "model"}
        missing = sorted(required - set(model))
        if missing:
            raise RuntimeError(f"Profile {key!r} is missing model keys: {', '.join(missing)}.")
        try:
            ctx = int(spec.get("ctx", 32768))
            min_vram = float(spec.get("min_vram_gb", 10))
        except (ValueError, TypeError) as e:
            raise RuntimeError(f"Profile {key!r} has invalid ctx/min_vram_gb: {e}") from None
        if ctx <= 0 or min_vram < 0:
            raise RuntimeError(f"Profile {key!r} needs ctx > 0 and min_vram_gb >= 0.")
        raw_args = spec.get("engine_args", [])
        if not isinstance(raw_args, list):
            raise RuntimeError(f"Profile {key!r} engine_args must be a list.")
        raw_env = spec.get("engine_env", [])
        if not isinstance(raw_env, list):
            raise RuntimeError(f"Profile {key!r} engine_env must be a list.")
        env = tuple(str(item) for item in raw_env)
        for item in env:
            if "=" not in item or item.startswith("="):
                raise RuntimeError(f"Profile {key!r} engine_env entry must be KEY=VALUE: {item!r}")
        profiles[key] = Profile(engine_name, model, ctx, min_vram,
                                str(spec.get("description", "")),
                                tuple(str(a) for a in raw_args), env)
    return profiles


INKLING_RUNTIME_TAG = "b12631-mix-acc0843"
INKLING_RUNTIME_ASSET = f"app-{INKLING_RUNTIME_TAG}-linux-x64-cuda12-older.tar.gz"
INKLING_RUNTIME_SHA256 = "e48cb44b8b93c3f9af40aec18baf1b675dafe34b80fbfc3d00e66cc8b34ce524"
INKLING_RUNTIME_URL = (f"https://github.com/unslothai/llama.cpp/releases/download/"
                       f"{INKLING_RUNTIME_TAG}/{INKLING_RUNTIME_ASSET}")
# Strata source. "ninnix-sok" is the T4-validated harness: measured 27-33 tok/s
# on 2xT4 and validated OpenCode tool calls. It tracks upstream Strata for sm_75,
# so no engine patches are needed; this selects the install/test source.
STRATA_FORK = os.environ.get("BORROW_STRATA_FORK", "ninnix-sok").strip().lower()
STRATA_FORKS = {
    "upstream": dict(repo="Niko1221/Strata",
                     install="https://github.com/Niko1221/Strata/releases/latest/download/install.sh"),
    "ninnix-sok": dict(repo="Ninnix/sok",
                       install="https://github.com/Niko1221/Strata/releases/latest/download/install.sh"),
}
STRATA_INSTALL_OVERRIDE = os.environ.get("BORROW_STRATA_INSTALL_URL", "").strip()


def strata_install_url():
    """Install script for the selected fork; an explicit URL overrides it."""
    if STRATA_INSTALL_OVERRIDE:
        return STRATA_INSTALL_OVERRIDE
    fork = STRATA_FORKS.get(STRATA_FORK)
    if fork is None:
        raise RuntimeError(f"Unknown Strata fork {STRATA_FORK!r}. Choose one of: {', '.join(STRATA_FORKS)}.")
    return fork["install"]
# ---------------------------------------------------------------------------------

WORK = None          # chosen at runtime (needs lots of free disk)
SERVER_BIN = None
STRATA_BIN = None
API_KEY = secrets.token_urlsafe(24)
SERVER_PROC = None
TUNNEL_PROC = None
MODEL_PREPARE_ERROR = None   # recoverable download error; fallback may still succeed
ACTIVE_ENGINE = None         # engine of the profile currently being served
SERVE_SECONDS = int(os.environ.get("BORROW_SERVE_SECONDS", "0") or 0)   # 0 = serve until stopped
_LIVE_PROC = object()        # sentinel: use SERVER_PROC unless a caller opts out


def sh(cmd, cwd=None, log=None, show_progress=False, quiet=False):
    """Run a shell command. Full output goes to `log`. On failure print the last 60 lines and raise."""
    log = log or f"{WORK or '/tmp'}/last_cmd.log"
    out, last_pct = [], -10
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, executable="/bin/bash",
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            f.write(line)
            out.append(line)
            if show_progress:
                m = re.match(r"\[\s*(\d+)%\]", line)
                if m and int(m.group(1)) >= last_pct + 10:
                    last_pct = int(m.group(1))
                    print(f"  build progress: {last_pct}%", flush=True)
        p.wait()
    if p.returncode != 0:
        if not quiet:
            print("".join(out[-60:]))
        raise RuntimeError(f"Command failed (exit {p.returncode}): {cmd}\nFull log: {log}")
    return "".join(out)


def check_internet():
    try:
        requests.get("https://huggingface.co", headers=UA, timeout=10)
    except requests.RequestException:
        raise RuntimeError("No internet access (DNS lookup failed). Fix: Kaggle right sidebar > Session options "
                           "> Internet > On. If the toggle is greyed out, verify your phone number in your "
                           "Kaggle account settings first. Then run this cell again.") from None


def check_gpus():
    """Return (CUDA arch list like '75', total VRAM in GB). Raise a clear error if there is no GPU."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True)
        lines = [l for l in r.stdout.strip().splitlines() if l.strip()] if r.returncode == 0 else []
    except FileNotFoundError:
        lines = []
    if not lines:
        raise RuntimeError("No GPU found. Sidebar > Session options > Accelerator > GPU T4 x2, then restart.")
    caps, total_mb = set(), 0
    for i, l in enumerate(lines):
        name, mem, cap = [x.strip() for x in l.split(",")]
        print(f"GPU {i}: {name} | {int(float(mem))/1024:.1f} GB | compute capability {cap}")
        caps.add(cap.replace(".", ""))
        total_mb += int(float(mem))
    return ";".join(sorted(caps)), total_mb / 1024


def pick_workdir(need_gb=35):
    """Pick the writable location with the most free disk (the 30B model alone is ~19 GB)."""
    best, best_free = None, -1
    for d in ("/kaggle/temp", "/tmp", "/kaggle/working"):
        if os.path.isdir(d) and os.access(d, os.W_OK):
            free = shutil.disk_usage(d).free / 1e9
            print(f"  disk {d}: {free:.0f} GB free")
            if free > best_free:
                best, best_free = d, free
    if best is None:
        raise RuntimeError("No writable directory found.")
    if best_free < need_gb:
        print(f"WARNING: only {best_free:.0f} GB free in {best}; the download may fail.")
    path = os.path.join(best, "borrow_server")
    os.makedirs(path, exist_ok=True)
    return path


def profile_order(total_vram, profiles=None):
    """Profiles to try: the selected one first, or every one that fits under 'auto'."""
    profiles = profiles or PROFILES
    if PROFILE != "auto" and PROFILE not in profiles:
        raise RuntimeError(f"Profile {PROFILE!r} not found. Available: {', '.join(profiles)}.")
    order = [k for k, p in profiles.items() if total_vram >= p.min_vram_gb]
    if PROFILE != "auto":
        order = [PROFILE] + [k for k in order if k != PROFILE]
    if not order:
        raise RuntimeError(f"Only {total_vram:.0f} GB VRAM visible; no profile fits.")
    return order


class GpuError(RuntimeError):
    """The server runs on CPU. A problem with llama-server itself, so trying other models won't help."""


def find_nvcc():
    path = shutil.which("nvcc")
    if path:
        return path
    for c in ["/usr/local/cuda/bin/nvcc"] + sorted(glob.glob("/usr/local/cuda-*/bin/nvcc")):
        if os.path.exists(c):
            return c
    return None


def find_libcuda():
    """Locate libcuda (the NVIDIA driver library) so CMake can link against it.
    Prefers the real driver library; falls back to the CUDA toolkit's stub."""
    found = []
    try:
        out = subprocess.run("ldconfig -p", shell=True, capture_output=True, text=True).stdout
        found += [l.split("=>")[-1].strip() for l in out.splitlines() if "libcuda.so" in l and "=>" in l]
    except Exception:
        pass
    for pat in ("/usr/lib/x86_64-linux-gnu/libcuda.so*", "/usr/lib64/libcuda.so*",
                "/usr/local/nvidia/lib64/libcuda.so*", "/usr/local/cuda*/targets/x86_64-linux/lib/stubs/libcuda.so",
                "/usr/local/cuda*/lib64/stubs/libcuda.so"):
        found += glob.glob(pat)
    found = [f for f in dict.fromkeys(found) if os.path.exists(f)]
    real = [f for f in found if "/stubs/" not in f]
    stubs = [f for f in found if "/stubs/" in f]
    return (real or stubs or [None])[0]


def cuda_lib_dirs():
    """Every plausible CUDA library directory, including pip wheels and the ldconfig cache.

    Kaggle images keep libcudart/libcublas in site-packages/nvidia/*/lib, not /usr/local/cuda.
    ggml drops a CUDA backend whose shared libs do not resolve and prints only "(none)".
    """
    dirs = []
    for pattern in ("/usr/local/cuda/lib64", "/usr/local/nvidia/lib64",
                    "/usr/local/cuda*/targets/x86_64-linux/lib",
                    "/usr/local/cuda-*/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"):
        dirs += glob.glob(pattern)
    try:
        import sysconfig
        purelib = sysconfig.get_paths().get("purelib") or ""
    except Exception:
        purelib = ""
    if purelib:
        dirs += glob.glob(os.path.join(purelib, "nvidia", "*", "lib"))
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            if any(name in line for name in ("libcudart.so.12", "libcublas.so.12", "libcuda.so.1")):
                path = line.split("=>")[-1].strip()
                if path:
                    dirs.append(os.path.dirname(path))
    except Exception:
        pass
    return list(dict.fromkeys(d for d in dirs if os.path.isdir(d)))


def missing_shared_libs(path):
    """Shared libraries ldd cannot resolve for `path` (empty when ldd is unavailable)."""
    try:
        out = subprocess.run(["ldd", path], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return []
    return [line.split("=>")[0].strip() for line in out.splitlines() if "not found" in line]


def server_env(binary):
    """Env for llama-server: its own dir (libggml-cuda.so) plus CUDA runtime libs on the path.
    A sibling lib/ (conda prefix) goes before the system CUDA so its newer cuBLAS/cudart win."""
    env = dict(os.environ)
    bindir = os.path.dirname(binary)
    dirs = ([bindir] + glob.glob(os.path.join(os.path.dirname(bindir), "lib"))
            + cuda_lib_dirs() + glob.glob("/usr/local/nvidia/lib64"))
    env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(dirs + [env.get("LD_LIBRARY_PATH", "")]))
    env["GGML_BACKEND_PATH"] = bindir   # dynamic backend loader: find libggml-cuda.so
    return env


def download_runtime_archive(path):
    """Fetch the pinned Inkling-capable runtime during normal notebook startup."""
    if os.path.isfile(path):
        digest = hashlib.sha256()
        with open(path, "rb") as existing:
            for chunk in iter(lambda: existing.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() == INKLING_RUNTIME_SHA256:
            return
        print("  Cached CUDA runtime is incomplete; downloading a fresh copy.")
    partial = path + ".part"
    for attempt in range(2):
        try:
            with requests.get(INKLING_RUNTIME_URL, stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                total = int(response.headers.get("content-length", 0))
                received, last_report = 0, -1
                digest = hashlib.sha256()
                with open(partial, "wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        output.write(chunk)
                        digest.update(chunk)
                        received += len(chunk)
                        progress = received // (50 * 1024 * 1024)
                        if progress > last_report:
                            last_report = progress
                            print(f"  CUDA runtime: {received / 1e6:.0f} MB"
                                  + (f" / {total / 1e6:.0f} MB" if total else ""), flush=True)
                if total and received != total:
                    raise RuntimeError(f"Incomplete runtime download ({received}/{total} bytes)")
                if digest.hexdigest() != INKLING_RUNTIME_SHA256:
                    raise RuntimeError("CUDA runtime checksum did not match the published release")
            os.replace(partial, path)
            return
        except Exception:
            if os.path.exists(partial):
                os.unlink(partial)
            if attempt:
                raise
            print("  CUDA runtime download interrupted; retrying...", flush=True)


def try_inkling_runtime():
    """Use Unsloth's pinned CUDA 12 build with Inkling 2 support; never compile on startup."""
    global SERVER_BIN
    runtime_dir = f"{WORK}/inkling-llama-{INKLING_RUNTIME_TAG}"
    for root in (runtime_dir,):
        for binary in (f"{root}/build/bin/llama-server", f"{root}/llama-server"):
            if os.path.isfile(binary):
                ok, out = cuda_check(binary)
                if ok:
                    SERVER_BIN = binary
                    print("Inkling-capable CUDA runtime already available.")
                    return
                print("  Cached runtime cannot see CUDA: " + out[-500:])
    archive = f"{WORK}/{INKLING_RUNTIME_ASSET}"
    print("Downloading Inkling-capable CUDA runtime (no source compilation)...", flush=True)
    download_runtime_archive(archive)
    os.makedirs(runtime_dir, exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        # The release is pinned, but reject paths that would escape our work directory.
        runtime_root = os.path.realpath(runtime_dir)
        for member in bundle.getmembers():
            dest = os.path.realpath(os.path.join(runtime_dir, member.name))
            if dest != runtime_root and not dest.startswith(runtime_root + os.sep):
                raise RuntimeError(f"Unsafe path in runtime archive: {member.name}")
            if member.issym() or member.islnk():
                target = os.path.realpath(os.path.join(os.path.dirname(dest), member.linkname))
                if target != runtime_root and not target.startswith(runtime_root + os.sep):
                    raise RuntimeError(f"Unsafe link in runtime archive: {member.name}")
        bundle.extractall(runtime_dir)
    candidates = []
    for root, _, files in os.walk(runtime_dir):
        if "llama-server" in files:
            candidates.append(os.path.join(root, "llama-server"))
    for binary in sorted(candidates, key=lambda p: ("/build/bin/" not in p, len(p))):
        os.chmod(binary, 0o755)
        ok, out = cuda_check(binary)
        if ok:
            SERVER_BIN = binary
            print(f"Inkling-capable CUDA runtime verified: {binary}")
            return
        print("  Runtime GPU check: " + out[-800:])
    raise RuntimeError("The Inkling CUDA runtime downloaded but could not see the GPU. "
                       "Check the GPU accelerator and CUDA driver; source compilation was skipped.")


def try_prebuilt_llama():
    """Install llama.cpp's CUDA 12 build from conda-forge (~1-2 min) instead of compiling (~15 min).
    The GitHub release binaries are built on Ubuntu 24.04 and need glibc 2.39, which Kaggle lacks.
    conda-forge's build needs only glibc 2.17, includes T4 (sm_75) kernels and brings its own CUDA runtime."""
    global SERVER_BIN
    prefix = f"{WORK}/llama-conda"
    binary = f"{prefix}/bin/llama-server"
    try:
        if not os.path.exists(binary):
            mm = f"{WORK}/micromamba"
            if not os.path.exists(mm):
                sh(f"wget -q -O {mm} https://github.com/mamba-org/micromamba-releases/releases/latest/download/"
                   f"micromamba-linux-64 && chmod +x {mm}", log=f"{WORK}/conda_install.log", quiet=True)
            print("  Installing prebuilt llama.cpp (CUDA 12) from conda-forge...")
            sh(f"CONDA_OVERRIDE_CUDA=12 MAMBA_ROOT_PREFIX={WORK}/mamba {mm} create -y -p {prefix} "
               f"-c conda-forge 'llama.cpp=*=cuda12*'", log=f"{WORK}/conda_install.log", quiet=True)
        ok, out = cuda_check(binary)
        if ok:
            SERVER_BIN = binary
            print(f"  Prebuilt llama-server verified on GPU: {SERVER_BIN}")
            return True
        print("  Prebuilt llama-server cannot see the GPU, compiling instead. It said:\n" + out[-1500:])
    except Exception as e:
        print(f"  Prebuilt install failed, compiling instead. ({e})")
    return False


def cuda_check(binary):
    """(True, output) if this llama-server can see a CUDA GPU. `--version` is no proof: a build whose CUDA
    backend fails to load still runs, silently on CPU. A usable GPU shows up as a 'CUDA0: Tesla T4' line."""
    try:
        r = subprocess.run([binary, "--list-devices"], capture_output=True, text=True,
                           env=server_env(binary), timeout=120)
        out = (r.stdout + r.stderr).strip()
        backend = os.path.join(os.path.dirname(binary), "libggml-cuda.so")
        missing = missing_shared_libs(backend) if os.path.exists(backend) else []
        if missing:
            out += "\nlibggml-cuda.so is missing: " + ", ".join(missing)
        return r.returncode == 0 and re.search(r"\bCUDA\d+:", out) is not None, out
    except Exception as e:
        return False, str(e)


def gpu_mem_used_gb():
    """VRAM in use across all GPUs (GB), or -1 if nvidia-smi fails."""
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return sum(float(x) for x in r.stdout.split()) / 1024 if r.returncode == 0 else -1


def setup_llama_cpp(arch, require_inkling=False):
    global SERVER_BIN
    if require_inkling:
        try:
            try_inkling_runtime()
            return
        except Exception as e:
            print(f"Pinned Inkling runtime unusable ({e}); building the Unsloth fork for sm_{arch}.")
            build_llama_cpp(arch, source_url="https://github.com/unslothai/llama.cpp",
                            ref=INKLING_RUNTIME_TAG, src_dir=f"{WORK}/llama-inkling.cpp",
                            force=True)
            return
    if SERVER_BIN and os.path.exists(SERVER_BIN):
        ok, out = cuda_check(SERVER_BIN)
        if ok:
            print("llama-server already available and sees the GPU, skipping.")
            return
        print("Existing llama-server cannot see the GPU, rebuilding it. It said:\n" + out[-1500:])
        shutil.rmtree(os.path.dirname(os.path.dirname(SERVER_BIN)), ignore_errors=True)   # its build/ folder
    print("Checking for prebuilt CUDA-accelerated llama-server (fast setup)...")
    if try_prebuilt_llama():
        return
    print("Compiling llama.cpp from source (fallback)...")
    build_llama_cpp(arch)


def build_llama_cpp(arch, source_url="https://github.com/ggml-org/llama.cpp",
                    ref=None, src_dir=None, force=False):
    global SERVER_BIN
    if not force and SERVER_BIN and os.path.exists(SERVER_BIN):
        print("llama-server already built, skipping.")
        return
    # Check for existing binary in mounted Kaggle dataset or working dir
    for input_dir in (() if force else ("/kaggle/input", "/kaggle/working")):
        if os.path.isdir(input_dir):
            for root, _, files in os.walk(input_dir):
                if "llama-server" in files:
                    cand = os.path.join(root, "llama-server")
                    os.chmod(cand, 0o755)
                    ok, out = cuda_check(cand)
                    if ok:
                        SERVER_BIN = cand
                        print(f"Using pre-built llama-server from dataset: {SERVER_BIN} [0s wait!]")
                        return

    nvcc = find_nvcc()
    if not nvcc:
        raise RuntimeError("CUDA compiler (nvcc) not found. Make sure a GPU accelerator is selected.")
    os.environ["CUDACXX"] = nvcc
    os.environ["PATH"] = os.path.dirname(nvcc) + ":" + os.environ["PATH"]
    if not shutil.which("cmake"):
        sh("pip install -q cmake ninja", quiet=True)
    elif not shutil.which("ninja"):
        sh("pip install -q ninja", quiet=True)

    src = src_dir or f"{WORK}/llama.cpp"
    if not os.path.isdir(src):
        branch = f"--branch {ref} " if ref else ""
        sh(f"git clone --depth 1 {branch}{source_url} {src}")
    sh("rm -rf build", cwd=src)

    generator = "-G Ninja" if shutil.which("ninja") else ""
    base_flags = (f"{generator} -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER={nvcc} -DCMAKE_CUDA_ARCHITECTURES='{arch}' "
                  "-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DLLAMA_OPENSSL=OFF "
                  "-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF")
    cfg_log = f"{WORK}/cmake_configure.log"
    libcuda = find_libcuda()
    print("CUDA driver library:", libcuda or "not found")
    attempts = []
    if libcuda:
        attempts.append((f"linking driver lib {libcuda}", f"-DCUDA_cuda_driver_LIBRARY={libcuda}"))
    # Fallback: skip CUDA VMM so the driver library is not needed at link time (tiny perf cost)
    attempts.append(("without CUDA VMM", "-DGGML_CUDA_NO_VMM=ON"))
    for desc, extra in attempts:
        print(f"Configuring ({desc})...")
        sh("rm -rf build", cwd=src)
        try:
            sh(f"cmake -B build {base_flags} {extra}", cwd=src, log=cfg_log, quiet=True)
            break
        except RuntimeError:
            print("  configure attempt failed, trying next option...")
    else:
        print("".join(open(cfg_log).readlines()[-60:]))
        raise RuntimeError(f"cmake configure failed with every option. Full log: {cfg_log}")

    jobs = os.cpu_count() or 4
    print(f"Compiling with {jobs} jobs (accelerated with Ninja)...")
    sh(f"cmake --build build --config Release -j{jobs} --target llama-server",
       cwd=src, log=f"{WORK}/cmake_build.log", show_progress=True)
    SERVER_BIN = f"{src}/build/bin/llama-server"
    if not os.path.exists(SERVER_BIN):
        raise RuntimeError(f"Build finished but {SERVER_BIN} is missing. See {WORK}/cmake_build.log")
    print("Built:", SERVER_BIN)


def download_model(repo, quant):
    # 1. First check if model is already available on disk (e.g. attached as a Kaggle Dataset)
    for input_dir in ("/kaggle/input", "/kaggle/working"):
        if os.path.isdir(input_dir):
            for root, _, files in os.walk(input_dir):
                for f in files:
                    if f.lower().endswith(".gguf") and quant.lower() in f.lower() and "mmproj" not in f.lower():
                        found = os.path.join(root, f)
                        size_gb = os.path.getsize(found) / 1e9
                        print(f"Using pre-mounted model from dataset: {found} ({size_gb:.1f} GB) [0s wait!]")
                        return found

    # 2. Configure Hugging Face cache and transfer settings
    os.environ["HF_HUB_DISABLE_XET"] = "1"              # Prevents Xet protocol hanging/deadlocks on Kaggle
    os.environ["HF_HOME"] = f"{WORK}/hf_cache"          # Keeps cache on same disk partition to prevent duplicate copies

    if USE_HF_TRANSFER:
        try:
            import hf_transfer
        except ImportError:
            sh("pip install -q hf-transfer")
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    else:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

    try:
        from huggingface_hub import list_repo_files, hf_hub_download
    except ImportError:
        sh("pip install -q huggingface_hub")
        from huggingface_hub import list_repo_files, hf_hub_download
    files = [f for f in list_repo_files(repo)
             if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]
    matches = sorted([f for f in files if quant.lower() in f.lower()], key=len)
    if not matches:
        raise RuntimeError(f"No '{quant}' file in {repo}. Files available:\n" + "\n".join(files))
    print(f"Downloading {len(matches)} file(s) from {repo}...")
    try:
        paths = [hf_hub_download(repo, f, local_dir=f"{WORK}/models") for f in matches]
    except Exception as e:
        if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1":
            print(f"  hf-transfer stalled or failed ({e}). Retrying with resilient standard downloader...")
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            paths = [hf_hub_download(repo, f, local_dir=f"{WORK}/models") for f in matches]
        else:
            raise
    first = next((p for p in paths if "00001-of" in p), paths[0])   # split models: point at shard 1
    total = sum(os.path.getsize(p) for p in paths) / 1e9
    print(f"Model ready: {first} ({total:.1f} GB total)")
    return first


# ------------------------- engine-neutral process helpers -------------------------
def terminate_process(proc, timeout=10):
    """Terminate a launcher and its children. Both engines start in their own session."""
    if not proc or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            proc.kill()
        proc.wait()


def wait_for_server(base, log_path, timeout=600, proc=_LIVE_PROC,
                    allow_clean_exit=False, clean_exit_grace=60):
    """Poll /health until ready; print the log tail on early exit or timeout.

    A launcher that detaches its server passes allow_clean_exit=True: exit 0 means
    the server may be up independently. If no server answers within the short grace
    window, fail with the log tail instead of waiting out the full timeout.
    """
    tracked = SERVER_PROC if proc is _LIVE_PROC else proc
    deadline = time.time() + timeout
    detached_at = None
    while time.time() < deadline:
        if tracked is not None and tracked.poll() is not None:
            code = tracked.returncode
            if allow_clean_exit and code == 0:
                tracked = None          # launcher finished; the server is detached
                detached_at = detached_at or time.time()
            else:
                print(open(log_path, errors="replace").read()[-4000:])
                raise RuntimeError(f"Inference server exited early (code {code}). Log tail is printed above.")
        try:
            if requests.get(base + "/health", timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        if detached_at is not None and time.time() - detached_at > clean_exit_grace:
            print(open(log_path, errors="replace").read()[-4000:])
            raise RuntimeError(f"Launcher exited cleanly but no server became healthy within "
                               f"{clean_exit_grace}s. Log tail is printed above.")
        time.sleep(2)
    print(open(log_path, errors="replace").read()[-4000:])
    raise TimeoutError(f"Server did not become ready within {timeout // 60} minutes.")


def stop_server():
    global SERVER_PROC
    terminate_process(SERVER_PROC)
    SERVER_PROC = None


def start_server(model_path, ctx, repo, extra_args=(), extra_env=None):
    global SERVER_PROC
    stop_server()
    log_path = f"{WORK}/server.log"
    cmd = [SERVER_BIN, "-m", model_path, "-ngl", "99", "-c", str(ctx),
           "--host", "127.0.0.1", "--port", str(PORT),
           "--api-key", API_KEY, "--alias", "qwen"]
    if KV_CACHE_QUANT and KV_CACHE_QUANT != "f16":
        cmd += ["-ctk", KV_CACHE_QUANT, "-ctv", KV_CACHE_QUANT]
    cmd += list(extra_args)
    if re.search(r"Qwen3\.\d", repo) and not THINKING:   # Qwen3.5/3.6/3.8 can think; Qwen3-Coder can't
        cmd += ["--chat-template-kwargs", json.dumps({"enable_thinking": False})]
    env = server_env(SERVER_BIN)
    base_ld = env.get("LD_LIBRARY_PATH", "")
    env.update(extra_env or {})
    if extra_env and "LD_LIBRARY_PATH" in extra_env:
        env["LD_LIBRARY_PATH"] = extra_env["LD_LIBRARY_PATH"] + ":" + base_ld
    env.setdefault("LLAMA_ARG_FLASH_ATTN", "on")
    SERVER_PROC = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
                                   env=env, cwd=os.path.dirname(SERVER_BIN), start_new_session=True)
    deadline = time.time() + 600       # loading ~19 GB from disk can take a few minutes
    while time.time() < deadline:
        if SERVER_PROC.poll() is not None:
            print(open(log_path).read()[-4000:])
            raise RuntimeError("llama-server exited early. Log tail is printed above.")
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        print(open(log_path).read()[-4000:])
        raise TimeoutError("Server did not become ready within 10 minutes.")
    log = open(log_path, errors="replace").read()
    gpu_lines = [l.strip() for l in log.splitlines() if "offloaded" in l]
    vram = gpu_mem_used_gb()          # ground truth: the model's weights sit in VRAM, many GB of it
    if 0 <= vram < 1:
        print("\n".join(l for l in log.splitlines() if re.search(r"cuda|gpu|offload|error|fail", l, re.I))[-3000:])
        stop_server()
        raise GpuError(f"llama-server loaded the model on CPU (only {vram:.1f} GB VRAM in use). The GPU lines "
                           f"from its log are printed above; paste them to get this fixed. Full log: {log_path}")
    print(f"Server ready. {vram:.1f} GB VRAM in use.", gpu_lines[-1] if gpu_lines else "")


def test_chat(base, prompt="Say ready."):
    t0 = time.time()
    r = requests.post(base + "/v1/chat/completions",
                      headers={"Authorization": f"Bearer {API_KEY}", **UA},
                      json={"messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 128, "temperature": 0.2,
                            "top_p": 0.8, "top_k": 20}, timeout=90)
    r.raise_for_status()
    j = r.json()
    message = j["choices"][0]["message"]
    print(message.get("content") or message.get("reasoning_content") or "(reasoning only)")
    n, dt = j.get("usage", {}).get("completion_tokens"), time.time() - t0
    if n:
        print(f"\n[{n} tokens in {dt:.1f}s = {n/dt:.1f} tokens/sec]")


def selftest_tunnel(url):
    """Optional check from inside Kaggle. Never fatal: Kaggle's own network can fail to reach the
    public tunnel URL even though your computer reaches it fine."""
    import urllib3.util.connection as u3c
    original = u3c.allowed_gai_family
    u3c.allowed_gai_family = lambda: socket.AF_INET      # Kaggle has no IPv6 route; use IPv4 only
    try:
        for attempt in range(1, 6):
            try:
                test_chat(url)
                print("Tunnel self-test passed.")
                return True
            except Exception as e:
                print(f"  self-test attempt {attempt}/5 failed: {type(e).__name__}")
                time.sleep(4)
        try:
            host = url.split("//")[1]
            print("  DNS for tunnel host:", sorted({r[4][0] for r in socket.getaddrinfo(host, 443)}))
        except Exception as e:
            print("  DNS lookup failed:", e)
        print("Self-test from inside Kaggle did not pass. This check is optional: the server is still "
              "running. Test from your own computer using the URL and key printed below.")
        return False
    finally:
        u3c.allowed_gai_family = original


def stop_tunnel():
    global TUNNEL_PROC
    terminate_process(TUNNEL_PROC)
    TUNNEL_PROC = None


def start_tunnel():
    global TUNNEL_PROC
    stop_tunnel()
    cf = f"{WORK}/cloudflared"
    if not os.path.exists(cf):
        sh(f"wget -q -O {cf} https://github.com/cloudflare/cloudflared/releases/latest/download/"
           f"cloudflared-linux-amd64 && chmod +x {cf}")
    log_path = f"{WORK}/tunnel.log"
    TUNNEL_PROC = subprocess.Popen(
        [cf, "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate", "--protocol", "http2"],
        stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    url = None
    for _ in range(90):
        if TUNNEL_PROC.poll() is not None:
            break
        # (?!api\.) skips "api.trycloudflare.com", which cloudflared also prints in its logs
        m = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", open(log_path).read())
        if m:
            url = m.group(0)
            break
        time.sleep(1)
    if not url:
        print(open(log_path).read()[-3000:])
        raise RuntimeError("Could not get a tunnel URL. Log tail printed above; re-run the cell.")
    for _ in range(30):            # wait until the public URL actually answers
        try:
            if requests.get(url + "/health", headers=UA, timeout=5).status_code == 200:
                return url
        except requests.RequestException:
            pass
        time.sleep(2)
    print("Warning: tunnel URL created but not answering yet; it may need a few more seconds.")
    return url


def _preinstall_download_deps():
    """Install hf-transfer and huggingface_hub early so the download can start immediately."""
    try:
        import hf_transfer
    except ImportError:
        sh("pip install -q hf-transfer", quiet=True)
    try:
        import huggingface_hub
    except ImportError:
        sh("pip install -q huggingface_hub", quiet=True)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1" if USE_HF_TRANSFER else "0"


def _download_cloudflared():
    """Pre-download the cloudflared binary so tunnel start is instant."""
    cf = f"{WORK}/cloudflared"
    if not os.path.exists(cf):
        sh(f"wget -q -O {cf} https://github.com/cloudflare/cloudflared/releases/latest/download/"
           f"cloudflared-linux-amd64 && chmod +x {cf}")


# ------------------------------- engine adapters -------------------------------
def install_strata():
    """Install the official Strata release and return the absolute binary path."""
    global STRATA_BIN
    fork = STRATA_FORKS.get(STRATA_FORK, {})
    print(f"Strata source: {STRATA_FORK} ({fork.get('repo', 'custom')})")
    if STRATA_FORK != "upstream" and not STRATA_INSTALL_OVERRIDE:
        print("  this source tracks upstream; set BORROW_STRATA_INSTALL_URL for a patched fork")
    script = f"{WORK}/strata-install.sh"
    sh(f"curl -fsSL {strata_install_url()} -o {script} && sh {script}", log=f"{WORK}/strata_install.log")
    local_bin = os.path.expanduser("~/.local/bin")
    if local_bin not in os.environ["PATH"].split(os.pathsep):
        os.environ["PATH"] = local_bin + os.pathsep + os.environ["PATH"]
    STRATA_BIN = shutil.which("strata")
    if not STRATA_BIN:
        raise RuntimeError(f"Strata installed but 'strata' is not on PATH. Check {WORK}/strata_install.log")
    return STRATA_BIN


def prepare_llamacpp(arch, vram, profile):
    """Install llama-server and download the profile's GGUF in parallel; return the model path.

    Runtime errors are fatal. A model download error is recoverable under PROFILE=auto,
    so it is reported in MODEL_PREPARE_ERROR instead of aborting the fallback loop.
    """
    global MODEL_PREPARE_ERROR
    MODEL_PREPARE_ERROR = None
    errors, result, model_errors = [], [None], [None]

    def _binary():
        try:
            setup_llama_cpp(arch, "inkling" in profile.model["repo"].lower())
        except Exception as e:
            errors.append(e)

    def _model():
        try:
            _preinstall_download_deps()
            result[0] = download_model(profile.model["repo"], profile.model["quant"])
        except Exception as e:
            model_errors[0] = e   # a nested global would not reach the module scope

    threads = [threading.Thread(target=_binary, name="binary-setup"),
               threading.Thread(target=_model, name="model-download")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    MODEL_PREPARE_ERROR = model_errors[0]
    return result[0]


def launch_llamacpp(profile, prepared, api_key):
    start_server(prepared, profile.ctx, profile.model["repo"], profile.engine_args,
                 profile_env(profile))


def prepare_strata(arch, vram, profile):
    """Strata installs from the official release; it fetches model files during launch."""
    global STRATA_BIN
    STRATA_BIN = STRATA_BIN or shutil.which("strata") or install_strata()
    return STRATA_BIN


def stop_strata():
    """Stop Strata's detached server and the tunnel it started, then clean up the CLI."""
    global SERVER_PROC
    if STRATA_BIN and os.path.exists(STRATA_BIN):
        try:
            subprocess.run([STRATA_BIN, "launch", "--stop"], capture_output=True,
                           text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            pass  # nothing running, or already gone
    terminate_process(SERVER_PROC)
    SERVER_PROC = None


def launch_strata(profile, prepared, api_key):
    """Serve the profile's model with Strata's own Cloudflare access mode."""
    global SERVER_PROC
    stop_strata()
    env = dict(os.environ)
    env["STRATA_CLOUDFLARED"] = f"{WORK}/cloudflared"
    env["TUNNEL_TRANSPORT_PROTOCOL"] = "http2"   # Kaggle blocks cloudflared's default QUIC
    env.update(profile_env(profile))
    cmd = [prepared, "launch", "--family", profile.model["family"],
           "--model", profile.model["model"], "--context", f"{profile.ctx // 1024}k",
           "--yes", "--no-tui", "--port", str(PORT),
           "--access", "cloudflare", "--api-key", api_key]
    cmd += list(profile.engine_args)
    log_path = f"{WORK}/server.log"
    SERVER_PROC = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
    # Strata fetches packs during launch; the CLI exits 0 once the detached server is up.
    wait_for_server(f"http://127.0.0.1:{PORT}", log_path, timeout=1800,
                    proc=SERVER_PROC, allow_clean_exit=True)


def strata_public_url():
    """Strata owns the tunnel under --access cloudflare; read the URL it prints."""
    log_path = f"{WORK}/server.log"
    url, deadline = None, time.time() + 120
    while time.time() < deadline:
        log = open(log_path, errors="replace").read()
        m = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", log)
        if m:
            url = m.group(0)
            try:
                if requests.get(url + "/health", headers=UA, timeout=5).status_code == 200:
                    return url
            except requests.RequestException:
                pass  # tunnel may still be connecting
        time.sleep(2)
    if url:
        # Kaggle may not reach its own public URL even when the workstation can.
        print("Warning: Strata tunnel URL created but not answering yet; it may need a few more seconds.")
        return url
    print(open(log_path, errors="replace").read()[-3000:])
    raise RuntimeError("Strata did not publish a tunnel URL. Log tail printed above.")


def llamacpp_alive():
    return SERVER_PROC is not None and SERVER_PROC.poll() is None


def strata_alive():
    try:
        return requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


class EngineAdapter:
    """One lifecycle for every engine: prepare -> launch -> public_url -> stop."""

    def __init__(self, name, prepare, launch, public_url, stop, alive,
                 requires_cloudflared=False):
        self.name = name
        self.prepare = prepare
        self.launch = launch
        self.public_url = public_url
        self.stop = stop
        self.alive = alive
        self.requires_cloudflared = requires_cloudflared


ENGINES = {
    "llamacpp": EngineAdapter("llamacpp", prepare_llamacpp, launch_llamacpp,
                              start_tunnel, stop_server, llamacpp_alive),
    "strata": EngineAdapter("strata", prepare_strata, launch_strata,
                            strata_public_url, stop_strata, strata_alive,
                            requires_cloudflared=True),
}


def get_engine(name):
    """Validate the engine name chosen by a profile and return its adapter."""
    engine = str(name or "").strip().lower()
    if engine not in ENGINES:
        raise RuntimeError(f"Unknown inference engine {engine!r}. Choose one of: {', '.join(sorted(ENGINES))}.")
    return ENGINES[engine]


def profile_label(name, profile):
    """Human-readable profile label for logs."""
    detail = profile.description or f"{profile.engine}:{profile.model}"
    return f"{name} [{detail}]"


def profile_env(profile):
    """Parse a profile's KEY=VALUE engine environment into a dict."""
    env = {}
    for item in profile.engine_env:
        key, _, value = item.partition("=")
        env[key] = value
    return env


def main():
    global WORK, SERVER_BIN, ACTIVE_ENGINE
    t_start = time.time()
    print("[1/5] Checking internet, GPUs and disk")
    check_internet()
    arch, total_vram = check_gpus()
    WORK = pick_workdir()
    SERVER_BIN = f"{WORK}/llama.cpp/build/bin/llama-server"
    profiles = load_profiles()
    order = profile_order(total_vram, profiles)
    print("Profiles to try, best first:", " -> ".join(order))
    first_name = order[0]
    first_profile = profiles[first_name]
    engine = get_engine(first_profile.engine)
    active_name = first_name
    ACTIVE_ENGINE = engine

    print(f"[2/5] Preparing {profile_label(first_name, first_profile)} with {engine.name}")
    prepared, prepare_error, cloudflared_error = [None], [None], [None]

    def _task_engine():
        try:
            prepared[0] = engine.prepare(arch, total_vram, first_profile)
        except Exception as e:
            prepare_error[0] = e

    def _task_cloudflared():
        try:
            _download_cloudflared()
        except Exception as e:
            cloudflared_error[0] = e

    threads = [threading.Thread(target=_task_engine, name="engine-prepare"),
               threading.Thread(target=_task_cloudflared, name="cloudflared")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"  Prepare done in {time.time() - t_start:.0f}s")

    model_loaded, first_failure = False, None
    fatal_prepare = prepare_error[0] or (cloudflared_error[0] if engine.requires_cloudflared else None)
    if fatal_prepare:
        first_failure = fatal_prepare
        if PROFILE != "auto":
            raise fatal_prepare
        print(f"\nProfile {first_name} could not prepare: {fatal_prepare}")
    elif prepared[0] is not None:
        try:
            print(f"[3/5] Starting server with {profile_label(first_name, first_profile)}")
            engine.launch(first_profile, prepared[0], API_KEY)
            test_chat(f"http://127.0.0.1:{PORT}")
            model_loaded = True
        except GpuError:
            raise
        except Exception as e:
            try:
                engine.stop()
            except Exception:
                pass   # keep the original launch error
            first_failure = e
            print(f"\nProfile {first_name} failed to start: {e}")
    else:
        first_failure = MODEL_PREPARE_ERROR or "engine preparation returned no runtime"

    if not model_loaded and PROFILE != "auto":
        raise RuntimeError(f"Selected profile {first_name} failed: {first_failure}")

    if not model_loaded:
        remaining = [k for k in order if k != first_name]
        for i, name in enumerate(remaining):
            profile = profiles[name]
            candidate_engine = get_engine(profile.engine)
            print(f"[3/5] Trying fallback: {profile_label(name, profile)}")
            try:
                candidate = candidate_engine.prepare(arch, total_vram, profile)
                if candidate is None:
                    raise RuntimeError(MODEL_PREPARE_ERROR or "engine preparation returned no runtime")
                candidate_engine.launch(profile, candidate, API_KEY)
                test_chat(f"http://127.0.0.1:{PORT}")
                model_loaded, engine, active_name = True, candidate_engine, name
                ACTIVE_ENGINE = engine
                break
            except GpuError:
                raise
            except Exception as e:
                try:
                    candidate_engine.stop()
                except Exception:
                    pass   # keep the original failure
                first_failure = e
                if i == len(remaining) - 1:
                    break
                print(f"\nProfile {name} failed: {e}\nFalling back...\n")

    if not model_loaded:
        raise RuntimeError(f"All profiles failed; last error: {first_failure}")

    print("[4/5] Opening tunnel")
    public_url = engine.public_url()

    print(f"\n[5/5] Ready in {time.time() - t_start:.0f}s")
    print("\n" + "=" * 70)
    print(f"URL: {public_url}")
    print(f"KEY: {API_KEY}")
    print(f"PROFILE: {active_name}")
    print(f"ENGINE: {engine.name}")
    print("=" * 70)
    print("\nConnection code (copy this line and paste it into borrow):")
    print(f"  {public_url} {API_KEY}")
    print("Keep this cell running. A new session means a new URL and key: run the cell again.")

    serve_deadline = time.time() + SERVE_SECONDS if SERVE_SECONDS > 0 else None
    try:
        while True:                    # hold the session open; notice if the server dies
            time.sleep(30)
            if serve_deadline and time.time() >= serve_deadline:
                print(f"Serve window finished ({SERVE_SECONDS}s); shutting down.")
                break
            if not engine.alive():
                log_path = f"{WORK}/server.log"
                tail = open(log_path, errors="replace").read()[-2000:] if os.path.exists(log_path) else "(no server log)"
                print(f"{engine.name} server stopped. Log tail:\n{tail}")
                break
            if TUNNEL_PROC is not None and TUNNEL_PROC.poll() is not None:
                print("Tunnel stopped. Run the cell again to get a new URL.")
                break
    except KeyboardInterrupt:
        print("Interrupted, shutting down.")
    finally:
        stop_selected_engine(engine)


def stop_selected_engine(engine=None):
    """Stop the active engine and any tunnel BORROW started, including on early failure."""
    try:
        target = engine or ACTIVE_ENGINE
        if target:
            target.stop()
        else:
            stop_server()
    except Exception:
        stop_server()
    stop_tunnel()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        stop_selected_engine()
        # print instead of re-raising: Jupyter's traceback printer can crash on chained errors
        print(f"\nFAILED: {e}")
