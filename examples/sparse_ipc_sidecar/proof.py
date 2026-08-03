import base64
import hashlib
import json
import os
import time

import requests
import torch

from vllm.distributed.weight_transfer.ipc_engine import IPCWeightTransferEngine


class SparseIPCProofExtension:
    def sparse_ipc_snapshot(self, name: str) -> dict:
        from vllm.model_executor.model_loader import reload as reload_module

        def reject_reload(*args, **kwargs):
            raise AssertionError("dense reload called")

        model = self.get_model()
        model.load_weights = reject_reload
        reload_module.initialize_layerwise_reload = reject_reload
        reload_module.finalize_layerwise_reload = reject_reload
        parameter = model.get_parameter(name).detach()
        raw = parameter.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        return {
            "cuda_uuid": str(torch.cuda.get_device_properties(parameter.device.index).uuid),
            "data_ptr": parameter.data_ptr(),
            "dtype": str(parameter.dtype),
            "engine": type(self.weight_transfer_engine).__name__,
            "pid": os.getpid(),
            "pid_namespace": os.readlink("/proc/self/ns/pid"),
            "raw": base64.b64encode(raw).decode(),
            "shape": list(parameter.shape),
        }


def post(url: str, body: dict | None = None) -> tuple[dict, float]:
    started = time.perf_counter()
    response = requests.post(url, json=body, timeout=300)
    elapsed_ms = (time.perf_counter() - started) * 1000
    response.raise_for_status()
    return (response.json() if response.content else {}), elapsed_ms


def snapshot(server: str, name: str) -> tuple[dict, float]:
    response, elapsed_ms = post(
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

    generation_request = {
        "model": "sparse-ipc-proof",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 8,
        "temperature": 0,
    }
    generation_before, generation_before_ms = post(
        f"{server}/v1/chat/completions", generation_request
    )
    before, snapshot_before_ms = snapshot(server, name)
    assert before["dtype"] == "torch.bfloat16"
    assert before["engine"] == "SparseIPCWeightTransferEngine"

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

    positions = torch.tensor([0, 17, 511, 1023], dtype=torch.long)
    original_raw = base64.b64decode(before["raw"])
    original = torch.frombuffer(bytearray(original_raw), dtype=torch.bfloat16)
    assert positions[-1] < original.numel()
    replacement = (original[positions].float() + 0.125).to(torch.bfloat16)
    assert torch.all(original[positions] != replacement).item()
    indices = positions.to(device=device, dtype=torch.int32)
    values = replacement.to(device=device)
    torch.cuda.synchronize(device)

    timings = {
        "generation_before_ms": generation_before_ms,
        "snapshot_before_ms": snapshot_before_ms,
    }
    _, timings["pause_ms"] = post(f"{server}/pause?mode=abort&clear_cache=true")
    _, timings["start_ms"] = post(f"{server}/start_weight_update")
    started = time.perf_counter()
    try:
        IPCWeightTransferEngine.trainer_send_weights(
            iter(((name, indices), (name, values))),
            {"send_mode": "http", "url": server, "packed": False},
        )
    except (requests.Timeout, requests.ConnectionError) as error:
        print(json.dumps({"ambiguous_update_failure": str(error)}), flush=True)
        while True:
            time.sleep(3600)
    timings["update_ms"] = (time.perf_counter() - started) * 1000
    _, timings["finish_ms"] = post(f"{server}/finish_weight_update")

    after, timings["snapshot_after_ms"] = snapshot(server, name)
    expected = original.clone()
    expected[positions] = replacement
    expected_raw = expected.view(torch.uint8).numpy().tobytes()
    after_raw = base64.b64decode(after["raw"])
    assert after_raw == expected_raw
    for field in (
        "cuda_uuid",
        "data_ptr",
        "dtype",
        "engine",
        "pid",
        "pid_namespace",
        "shape",
    ):
        assert after[field] == before[field]

    _, timings["resume_ms"] = post(f"{server}/resume")
    generation_after, timings["generation_after_ms"] = post(
        f"{server}/v1/chat/completions", generation_request
    )
    evidence = {
        "after_sha256": hashlib.sha256(after_raw).hexdigest(),
        "before_sha256": hashlib.sha256(original_raw).hexdigest(),
        "expected_sha256": hashlib.sha256(expected_raw).hexdigest(),
        "generation_after": generation_after,
        "generation_before": generation_before,
        "indices": positions.tolist(),
        "original_values": original[positions].tolist(),
        "parameter": name,
        "replacement_values": replacement.tolist(),
        "sidecar": {
            "cuda_uuid": str(torch.cuda.get_device_properties(device).uuid),
            "pid": os.getpid(),
            "pid_namespace": sidecar_pid_namespace,
        },
        "timings_ms": timings,
        "worker_after": {key: value for key, value in after.items() if key != "raw"},
        "worker_before": {key: value for key, value in before.items() if key != "raw"},
    }
    print(json.dumps(evidence, indent=2), flush=True)


if __name__ == "__main__":
    main()
