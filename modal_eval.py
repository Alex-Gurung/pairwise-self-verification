"""
Modal script for running V1-Infer pairwise verification evaluations on H100 GPUs.

Usage:
    # Code eval (3 GPUs)
    modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise.sh "openai/gpt-oss-20b" "" "test_livecodebench_v6" 0 -1 2.0 livecodebench_v6_prompt_default true medium 0.6 false livecodebench 1234 8 0.1 16 false true' --n-gpus 3

    # Math eval (3 GPUs)
    modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise_math.sh "openai/gpt-oss-20b" "" "aime_2025" 0 -1 2.0 true medium 1.0 false 1234 8 0.1 16 false' --n-gpus 3

Setup (one-time):
    1. pip install modal
    2. modal token set --token-id <id> --token-secret <secret>
    3. modal secret create hf-token HF_TOKEN=your_token
"""

import modal
import os

app = modal.App("v1-verification-eval")

# Persistent volumes
hf_cache_vol = modal.Volume.from_name("hf-cache-math", create_if_missing=True)
results_vol = modal.Volume.from_name("v1-eval-results", create_if_missing=True)
eval_cache_vol = modal.Volume.from_name("eval-cache", create_if_missing=True)

REPO_URL = "https://github.com/HarmanDotpy/pairwise-self-verification"

# Build image with all dependencies
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.0-devel-ubuntu22.04",
        add_python="3.10"
    )
    .apt_install("git", "git-lfs", "wget", "curl", "build-essential", "ninja-build", "libnuma-dev", "libnuma1")
    .pip_install(
        "torch==2.5.1", "torchvision==0.20.1", "torchaudio==2.5.1",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "sglang[all]==0.5.1.post1",
        extra_index_url="https://flashinfer.ai/whl/cu124/torch2.5/",
    )
    .pip_install(
        "datasets>=3.1.0", "huggingface_hub", "pydantic>=2.11.7",
        "hydra-core", "omegaconf", "numpy", "pandas", "polars", "tqdm", "termcolor",
        "scipy", "sympy", "antlr4-python3-runtime",
        "litellm", "pylatexenc", "regex", "math-verify", "tabulate",
    )
    .env({
        "HF_HOME": "/root/.cache/huggingface",
        "TRANSFORMERS_CACHE": "/root/.cache/huggingface/transformers",
        "HF_DATASETS_CACHE": "/root/.cache/huggingface/datasets",
        "NCCL_DEBUG": "WARN",
        "CUDA_HOME": "/usr/local/cuda",
        "SGLANG_DISABLE_CUSTOM_ALL_REDUCE": "1",
        "FLASHINFER_DISABLE_ALLREDUCE_FUSION": "1",
        "SGL_ENABLE_FLASHINFER_GEMM": "0",
    })
)

_common_kwargs = dict(
    image=image,
    timeout=60 * 60 * 24,
    secrets=[
        modal.Secret.from_name("hf-token"),
        modal.Secret.from_name("github-token"),
    ],
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
        "/eval-cache": eval_cache_vol,
    },
    cpu=16,
    memory=256 * 1024,
)


def _run_eval(cmd: str):
    """Core eval runner — clones repo, sets up environment, runs command."""
    import subprocess
    import time
    from datetime import datetime
    from pathlib import Path

    print(f"[{datetime.now()}] Starting V1 evaluation...")
    print(f"Command: {cmd}")

    import torch
    gpu_count = torch.cuda.device_count()
    # Set CUDA_VISIBLE_DEVICES based on actual GPU count
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(gpu_count))
    print(f"GPU count: {gpu_count}x H100")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ['CUDA_VISIBLE_DEVICES']}")

    # Set HF token
    hf_token = os.environ.get("HF_TOKEN", "")
    os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_token
    if hf_token:
        subprocess.run(["huggingface-cli", "login", "--token", hf_token], check=False, capture_output=True)

    # Clone repo
    print(f"[{datetime.now()}] Cloning {REPO_URL}...")
    github_token = os.environ.get("GITHUB_TOKEN", "")
    clone_url = REPO_URL
    if github_token:
        clone_url = REPO_URL.replace("https://github.com/", f"https://{github_token}@github.com/")

    subprocess.run(["git", "lfs", "install"], check=False, capture_output=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", clone_url, "/repo"],
        check=True, capture_output=True, text=True,
    )
    os.chdir("/repo")

    # Pull LFS files (datasets)
    print(f"[{datetime.now()}] Pulling LFS data files...")
    subprocess.run(["git", "lfs", "pull"], check=False, capture_output=True)

    # Fallback: if LFS files are still pointers (< 1KB), download from HuggingFace
    _hf_dataset_files = {
        "test_livecodebench.parquet": ("harman/v1-verification-datasets", "test_livecodebench.parquet"),
        "test_livecodebench_v6.parquet": ("harman/v1-verification-datasets", "test_livecodebench_v6.parquet"),
        "test_code_contests.parquet": ("harman/v1-verification-datasets", "test_code_contests.parquet"),
        "aime_2025.parquet": ("harman/v1-verification-datasets", "aime_2025.parquet"),
        "hmmt_feb_2025.parquet": ("harman/v1-verification-datasets", "hmmt_feb_2025.parquet"),
    }
    data_dir = Path("/repo/data")
    data_dir.mkdir(exist_ok=True)
    for fname, (repo_id, repo_fname) in _hf_dataset_files.items():
        fpath = data_dir / fname
        if not fpath.exists() or fpath.stat().st_size < 10000:  # LFS pointer is ~130 bytes
            print(f"[{datetime.now()}] Downloading {fname} from HuggingFace ({repo_id})...")
            try:
                from huggingface_hub import hf_hub_download
                hf_hub_download(repo_id, repo_fname, repo_type="dataset", local_dir=str(data_dir))
                print(f"  Downloaded: {fpath.stat().st_size / 1e6:.1f} MB")
            except Exception as e:
                print(f"  WARNING: Failed to download {fname}: {e}")

    # Symlink eval cache
    if os.path.exists("/repo/cache"):
        subprocess.run(["rm", "-rf", "/repo/cache"], check=False)
    os.symlink("/eval-cache", "/repo/cache")
    cache_files = list(Path("/eval-cache").glob("*.pkl")) if Path("/eval-cache").exists() else []
    print(f"[{datetime.now()}] Eval cache: {len(cache_files)} cached entries")

    # Set PYTHONPATH
    os.environ["PYTHONPATH"] = "/repo"

    # Set file descriptor limit
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(10000, hard), hard))

    # Verify setup
    print(f"[{datetime.now()}] Data files:")
    for f in Path("/repo/data").glob("*.parquet"):
        size_mb = f.stat().st_size / 1e6
        print(f"  {f.name}: {size_mb:.1f} MB")

    # Execute command
    print(f"[{datetime.now()}] Running evaluation...")
    print("=" * 80)

    start_time = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = "/repo"

    process = subprocess.Popen(
        ["bash", "-c", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )

    for line in process.stdout:
        try:
            print(line.decode('utf-8'), end='')
        except UnicodeDecodeError:
            print(line.decode('utf-8', errors='replace'), end='')

    process.wait()
    exit_code = process.returncode
    elapsed = time.time() - start_time

    if exit_code != 0:
        print(f"\n[{datetime.now()}] FAILED with exit code {exit_code} after {elapsed:.0f}s")
    else:
        print(f"\n[{datetime.now()}] SUCCESS in {elapsed:.0f}s ({elapsed/3600:.2f}h)")

    # Collect result parquets
    result_parquets = []
    for pattern in ["results/**/*.parquet", "results*/**/*.parquet"]:
        result_parquets.extend(Path("/repo").glob(pattern))
    print(f"[{datetime.now()}] Found {len(result_parquets)} result parquet(s):")
    for p in result_parquets:
        print(f"  {p.relative_to('/repo')}: {p.stat().st_size / 1e6:.1f} MB")

    # Upload results to HuggingFace Hub (reliable, bypasses Modal volume commit issues)
    hf_repo_id = os.environ.get("HF_RESULTS_REPO", None)
    if hf_repo_id:
        print(f"[{datetime.now()}] Uploading results to HuggingFace Hub ({hf_repo_id})...")
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(hf_repo_id, repo_type="dataset", exist_ok=True, private=True)
            for p in result_parquets:
                rel = str(p.relative_to("/repo"))
                print(f"  Uploading {rel} ({p.stat().st_size / 1e6:.1f} MB)...")
                api.upload_file(path_or_fileobj=str(p), path_in_repo=rel, repo_id=hf_repo_id, repo_type="dataset")
                print(f"  Uploaded {rel}")
            print(f"[{datetime.now()}] All results uploaded to HF: {hf_repo_id}")
        except Exception as e:
            print(f"[{datetime.now()}] WARNING: HF upload failed: {e}")
    else:
        print(f"[{datetime.now()}] Skipping HF upload (set HF_RESULTS_REPO env var to enable)")

    # Also try volume copy + commit (works for small results, may hang for large ones)
    for pattern in ["results*", "results*"]:
        for results_dir in Path("/repo").glob(pattern):
            if results_dir.is_dir():
                subprocess.run(["cp", "-r", str(results_dir), "/results/"], check=False)
    import threading
    print(f"[{datetime.now()}] Attempting volume commit (timeout=120s)...")
    commit_done = threading.Event()
    def _commit():
        try:
            results_vol.commit()
        except Exception:
            pass
        finally:
            commit_done.set()
    t = threading.Thread(target=_commit, daemon=True)
    t.start()
    if commit_done.wait(timeout=120):
        print(f"[{datetime.now()}] Volume commit done.")
    else:
        print(f"[{datetime.now()}] Volume commit timed out (120s). Results are on HF Hub.")

    return {"status": "success" if exit_code == 0 else "failed", "elapsed_seconds": elapsed, "exit_code": exit_code}


@app.function(gpu="H100:3", **_common_kwargs)
def run_eval_3gpu(cmd: str):
    return _run_eval(cmd)

@app.function(gpu="H100:4", **_common_kwargs)
def run_eval_4gpu(cmd: str):
    return _run_eval(cmd)

@app.function(gpu="H100:2", **_common_kwargs)
def run_eval_2gpu(cmd: str):
    return _run_eval(cmd)

@app.function(gpu="H100:5", **_common_kwargs)
def run_eval_5gpu(cmd: str):
    return _run_eval(cmd)

@app.function(gpu="H100:8", **_common_kwargs)
def run_eval_8gpu(cmd: str):
    return _run_eval(cmd)


@app.local_entrypoint()
def main(cmd: str, n_gpus: int = 3):
    """
    Run a single eval command on Modal.

    Args:
        cmd: Bash command to execute
        n_gpus: Number of H100 GPUs (2-8)
    """
    print("=" * 60)
    print("V1-Infer Evaluation on Modal")
    print("=" * 60)
    print(f"Command: {cmd}")
    print(f"GPUs:    {n_gpus}x H100")
    print("=" * 60)

    gpu_funcs = {2: run_eval_2gpu, 3: run_eval_3gpu, 4: run_eval_4gpu, 5: run_eval_5gpu, 8: run_eval_8gpu}
    func = gpu_funcs.get(n_gpus, run_eval_3gpu)
    result = func.remote(cmd)

    print()
    print("=" * 60)
    print(f"Status:   {result['status']}")
    print(f"Duration: {result['elapsed_seconds']:.0f}s ({result['elapsed_seconds']/3600:.2f}h)")
    print("=" * 60)
    print("Download results: modal volume get v1-eval-results /results ./local_results/")
