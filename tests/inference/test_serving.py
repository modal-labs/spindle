import io
import threading
from unittest.mock import Mock, patch

import pytest

from spindle.inference.serving import (
    sglang_busy,
    start_fft_sidecar,
    start_sglang,
    supervise_children,
    terminate,
)


def test_full_sglang_uses_cpu_weight_staging() -> None:
    with patch("subprocess.Popen") as popen:
        start_sglang(
            "/model",
            port=8001,
            context_length=1024,
            max_loras_per_batch=1,
            max_loaded_loras=1,
            max_lora_rank=1,
            max_running_requests=64,
            enable_lora=False,
            weight_update_staging="cpu",
            weight_update_max_compile_group_gb=16,
            schedule_policy="lpm",
        )
    command = popen.call_args.args[0]
    assert "--enable-lora" not in command
    assert command[command.index("--weight-update-staging") + 1] == "cpu"
    assert command[command.index("--weight-version") + 1] == "0"
    assert command[command.index("--weight-update-max-compile-group-gb") + 1] == "16"
    assert command[command.index("--schedule-policy") + 1] == "lpm"


def test_sglang_supports_hybrid_moe_parallelism() -> None:
    with patch("subprocess.Popen") as popen:
        start_sglang(
            "/model",
            port=8001,
            context_length=65_536,
            max_loras_per_batch=1,
            max_loaded_loras=1,
            max_lora_rank=1,
            max_running_requests=64,
            tensor_parallel_size=1,
            expert_parallel_size=4,
            parallel_world_size=4,
            memory_fraction=0.9,
            enable_lora=False,
        )
    command = popen.call_args.args[0]
    assert command[command.index("--tp-size") + 1] == "4"
    assert command[command.index("--dp-size") + 1] == "4"
    assert command[command.index("--ep-size") + 1] == "4"
    assert command[command.index("--mem-fraction-static") + 1] == "0.9"
    assert "--enable-dp-attention" in command


def test_child_supervisor_terminates_sibling_and_retires_unexpected_exit() -> None:
    exited = Mock()
    exited.poll.return_value = 1
    sibling = Mock()
    sibling.poll.return_value = None
    retired = threading.Event()

    with patch("spindle.inference.serving.terminate") as terminate:
        supervisor = supervise_children(exited, sibling, on_exit=retired.set)
        supervisor.join(timeout=1)

    assert not supervisor.is_alive()
    terminate.assert_called_once_with(sibling)
    assert retired.is_set()

    stop = threading.Event()
    stop.set()
    retired.clear()
    with patch("spindle.inference.serving.terminate") as terminate:
        supervisor = supervise_children(exited, sibling, stop=stop, on_exit=retired.set)
        supervisor.join(timeout=1)
    assert not retired.is_set()
    terminate.assert_not_called()


def test_fft_sidecar_receives_store_scope() -> None:
    with patch("subprocess.Popen") as popen:
        start_fft_sidecar(
            port=8000,
            sglang_port=8001,
            bulletin_root="/bulletin",
            bulletin_volume="bulletin",
            run_id="run-a",
            pinned_version=7,
        )
    command = popen.call_args.args[0]
    assert command[command.index("--run-id") + 1] == "run-a"
    assert command[command.index("--pinned-version") + 1] == "7"


def metrics(running: float, queued: float, finished: float) -> io.BytesIO:
    return io.BytesIO(
        f"""# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{{dp_rank="0"}} {running}
sglang:num_running_reqs 0.0
sglang:num_queue_reqs{{dp_rank="0"}} {queued}
sglang:num_requests_total{{dp_rank="0",is_streaming="false"}} {finished}
""".encode()
    )


def test_sglang_counts_running_queued_and_just_finished_requests_as_busy() -> None:
    pages = [metrics(0, 0, 4), metrics(2, 0, 4), metrics(0, 0, 6), metrics(0, 3, 6)]
    busy = sglang_busy(8001)
    with patch("urllib.request.urlopen", side_effect=[*pages, metrics(0, 0, 6)]):
        assert [busy() for _ in range(5)] == [False, True, True, True, False]


def test_sglang_without_request_metrics_is_an_error_not_idle() -> None:
    with (
        patch("urllib.request.urlopen", return_value=io.BytesIO(b"other 1\n")),
        pytest.raises(ValueError, match="num_running_reqs"),
    ):
        sglang_busy(8001)()


def test_terminate_ignores_already_exited_process_group() -> None:
    process = Mock(pid=4242)
    process.poll.return_value = None
    with patch("os.killpg", side_effect=ProcessLookupError):
        terminate(process)
