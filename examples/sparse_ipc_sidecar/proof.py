import base64
import hashlib
import json
import os
import time
from pathlib import Path

import requests
import torch

from vllm.distributed.weight_transfer.ipc_engine import IPCWeightTransferEngine


class SparseIPCProofExtension:
    def sparse_ipc_snapshot(self, name: str) -> dict:
        parameter = self.get_model().get_parameter(name).detach()
        raw = parameter.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        return {
            "container": os.environ["PROOF_CONTAINER"],
            "cuda_uuid": str(torch.cuda.get_device_properties(parameter.device.index).uuid),
            "data_ptr": parameter.data_ptr(),
            "dtype": str(parameter.dtype),
            "hostname": os.uname().nodename,
            "name": name,
            "pid": os.getpid(),
            "pid_namespace": os.readlink("/proc/self/ns/pid"),
            "raw": base64.b64encode(raw).decode(),
            "shape": list(parameter.shape),
        }


def call(method: str, url: str, body: dict | None = None) -> tuple[dict, float]:
    started = time.perf_counter()
    response = requests.request(method, url, json=body, timeout=300)
    elapsed_ms = (time.perf_counter() - started) * 1000
    response.raise_for_status()
    return response.json(), elapsed_ms


def snapshot(server: str, name: str) -> tuple[dict, float]:
    response, elapsed_ms = call(
        "POST",
        f"{server}/collective_rpc",
        {"method": "sparse_ipc_snapshot", "kwargs": {"name": name}},
    )
    assert len(response["results"]) == 1
    return response["results"][0], elapsed_ms


def main() -> None:
    server = os.environ.get("PROOF_SERVER", "http://127.0.0.1:8000")
    name = os.environ["PROOF_PARAMETER"]
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{server}/health", timeout=2).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        raise TimeoutError("vLLM did not become healthy")

    models = requests.get(f"{server}/v1/models", timeout=30).json()
    generation_request = {
        "model": models["data"][0]["id"],
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 8,
        "temperature": 0,
    }
    generation_before, generation_before_ms = call(
        "POST", f"{server}/v1/chat/completions", generation_request
    )
    before, snapshot_before_ms = snapshot(server, name)
    assert before["container"] == "vllm"
    assert before["dtype"] == "torch.bfloat16"

    matching_devices = [
        index
        for index in range(torch.cuda.device_count())
        if str(torch.cuda.get_device_properties(index).uuid) == before["cuda_uuid"]
    ]
    assert len(matching_devices) == 1
    device = matching_devices[0]
    torch.cuda.set_device(device)
    sidecar_pid_namespace = os.readlink("/proc/self/ns/pid")
    assert sidecar_pid_namespace != before["pid_namespace"]
    assert os.uname().nodename == before["hostname"]

    positions = torch.tensor([0, 17, 511, 1023], dtype=torch.long)
    original_raw = base64.b64decode(before["raw"])
    original = torch.frombuffer(bytearray(original_raw), dtype=torch.bfloat16)
    assert positions[-1] < original.numel()
    replacement = (original[positions].float() + 0.125).to(torch.bfloat16)
    assert not torch.equal(original[positions], replacement)
    indices = positions.to(device=device, dtype=torch.int32)
    values = replacement.to(device=device)
    torch.cuda.synchronize(device)

    timings = {
        "generation_before_ms": generation_before_ms,
        "snapshot_before_ms": snapshot_before_ms,
    }
    _, timings["pause_ms"] = call(
        "POST", f"{server}/pause?mode=abort&clear_cache=true"
    )
    _, timings["start_ms"] = call("POST", f"{server}/start_weight_update")
    started = time.perf_counter()
    IPCWeightTransferEngine.trainer_send_weights(
        iter(((name, indices), (name, values))),
        {"send_mode": "http", "url": server, "packed": False},
    )
    timings["update_ms"] = (time.perf_counter() - started) * 1000
    _, timings["finish_ms"] = call("POST", f"{server}/finish_weight_update")

    after, timings["snapshot_after_ms"] = snapshot(server, name)
    expected = original.clone()
    expected[positions] = replacement
    expected_raw = expected.view(torch.uint8).numpy().tobytes()
    after_raw = base64.b64decode(after["raw"])
    assert after_raw == expected_raw
    assert after["data_ptr"] == before["data_ptr"]
    assert after["dtype"] == before["dtype"]
    assert after["shape"] == before["shape"]
    assert after["pid"] == before["pid"]
    assert after["pid_namespace"] == before["pid_namespace"]

    _, timings["resume_ms"] = call("POST", f"{server}/resume")
    generation_after, timings["generation_after_ms"] = call(
        "POST", f"{server}/v1/chat/completions", generation_request
    )
    evidence = {
        "after_sha256": hashlib.sha256(after_raw).hexdigest(),
        "before_sha256": hashlib.sha256(original_raw).hexdigest(),
        "generation_after": generation_after,
        "generation_before": generation_before,
        "image": os.environ["PROOF_IMAGE"],
        "indices": positions.tolist(),
        "original_values": original[positions].tolist(),
        "parameter": name,
        "payload_bytes": indices.nbytes + values.nbytes,
        "replacement_values": replacement.tolist(),
        "sidecar": {
            "container": os.environ["PROOF_CONTAINER"],
            "cuda_uuid": str(torch.cuda.get_device_properties(device).uuid),
            "hostname": os.uname().nodename,
            "pid": os.getpid(),
            "pid_namespace": sidecar_pid_namespace,
        },
        "timings_ms": timings,
        "worker": {key: value for key, value in after.items() if key != "raw"},
    }
    Path("/proof/evidence.json").write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2), flush=True)


if __name__ == "__main__":
    main()
