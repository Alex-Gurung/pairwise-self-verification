"""
Backend server lifecycle management for SGLang and vLLM.

Provides launch_server() and stop_server() to abstract away backend-specific
server startup, health-checking, and teardown.
"""
import os
import time
import subprocess
import signal
import urllib.request
import urllib.error

from termcolor import colored


def _generate_port(config):
    """Generate a unique port using PID + time + random + seed to avoid collisions."""
    random_bytes = os.urandom(2)
    random_component = int.from_bytes(random_bytes, 'big') % 10000
    seed_value = config.rollout.get("seed", 0) or 0
    seed_judge_value = config.rollout.get("seed_judge", 0) or 0
    port = 30000 + ((os.getpid() + int(time.time() * 1000) + random_component + seed_value + seed_judge_value) % 10000)
    print(colored(f"Using generated port: {port} (PID={os.getpid()}, seed={seed_value}, seed_judge={seed_judge_value})", "yellow"))
    return port


def _wait_for_vllm_server(url, timeout=600):
    """Poll vLLM server until it responds on /v1/models."""
    models_url = url.rstrip("/") + "/models"
    start = time.time()
    while time.time() - start < timeout:
        try:
            req = urllib.request.Request(models_url)
            with urllib.request.urlopen(req, timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM server did not become ready at {url} within {timeout}s")


def _launch_sglang(config, seed):
    """Launch an SGLang server subprocess."""
    from sglang.utils import launch_server_cmd, wait_for_server

    cuda_graph_max_bs = config.model.get("cuda_graph_max_bs", 1024)
    sgl_cmd = (
        f"python3 -m sglang.launch_server"
        f" --model-path {config.model.path}"
        f" --host 0.0.0.0"
        f" --mem-fraction-static 0.85"
        f" --dp-size {config.model.dp_size}"
        f" --tp-size {config.model.tp_size}"
        f" --cuda-graph-max-bs {cuda_graph_max_bs}"
    )
    if seed is not None:
        sgl_cmd += f" --random-seed {int(seed)}"
    if "gpt-oss" in config.model.path.lower() or "gptoss" in config.model.path.lower():
        sgl_cmd += " --dtype bfloat16"
    if config.model.get("use_gptoss", False):
        sgl_cmd += " --reasoning-parser gpt-oss"
    if config.model.get("max_running_requests", None) is not None:
        sgl_cmd += f" --max-running-requests {config.model.max_running_requests}"

    target_port = _generate_port(config)
    server_process, port = launch_server_cmd(sgl_cmd, port=target_port)
    wait_for_server(f"http://localhost:{port}")
    api_base = f"http://localhost:{port}/v1"
    print(colored(f"SGLang server started on {api_base}", "green"))
    return server_process, api_base


def _launch_vllm(config, seed):
    """Launch a vLLM OpenAI-compatible API server subprocess."""
    target_port = _generate_port(config)

    cmd = [
        "python3", "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(config.model.path),
        "--host", "0.0.0.0",
        "--port", str(target_port),
        "--tensor-parallel-size", str(config.model.tp_size),
        "--gpu-memory-utilization", "0.85",
    ]
    # Only set --max-model-len if explicitly configured (vLLM defaults to model's native context length)
    max_model_len = config.model.get("max_model_len", None)
    if max_model_len:
        cmd += ["--max-model-len", str(max_model_len)]
    if config.model.dp_size > 1:
        cmd += ["--data-parallel-size", str(config.model.dp_size)]
    if seed is not None:
        cmd += ["--seed", str(int(seed))]
    if "gpt-oss" in config.model.path.lower() or "gptoss" in config.model.path.lower():
        cmd += ["--dtype", "bfloat16"]
    if config.model.get("use_gptoss", False):
        cmd += ["--enable-reasoning", "--reasoning-parser", "openai_gptoss"]

    print(colored(f"Starting vLLM server: {' '.join(cmd)}", "cyan"))
    server_process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    api_base = f"http://localhost:{target_port}/v1"
    _wait_for_vllm_server(api_base)
    print(colored(f"vLLM server started on {api_base}", "green"))
    return server_process, api_base


def launch_server(config, seed=None):
    """
    Launch an inference server based on config.

    Returns:
        (process, api_base): The server process (or None for external) and the API base URL.
    """
    use_sglang = getattr(config.model, "use_sglang", False)
    use_vllm = getattr(config.model, "use_vllm", False)

    if use_sglang and use_vllm:
        raise ValueError("Cannot enable both use_sglang and use_vllm. Choose one backend.")

    # External server mode: skip launching
    api_base = config.model.get("api_base", None)
    if api_base:
        print(colored(f"Using external server at {api_base}", "green"))
        return None, api_base

    if use_sglang:
        return _launch_sglang(config, seed)
    elif use_vllm:
        return _launch_vllm(config, seed)
    else:
        # Neither backend enabled and no external server
        raise ValueError(
            "No inference backend configured. Set use_sglang=true, use_vllm=true, "
            "or provide model.api_base for an external server."
        )


def stop_server(process):
    """Stop an inference server process (safe to call with None)."""
    if process is None:
        return

    print(colored("Stopping inference server...", "cyan"))

    # Try sglang's terminate_process first (handles process trees)
    try:
        from sglang.utils import terminate_process
        terminate_process(process)
        print(colored("Server stopped (sglang)", "green"))
        return
    except (ImportError, Exception):
        pass

    # Fallback for vLLM / generic subprocess
    try:
        process.terminate()
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)
    print(colored("Server stopped", "green"))
