import numpy as np
import pytest
from test_hyper_connection import _post_norm_model, _run_shape, _compare

@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("activate", [True, False])
def test_qwen4_decode_2048(model_runner, dtype, activate):
    streams = [1, 1, 8192]
    gate = [1, 1, 4]
    model, block = _post_norm_model(streams, gate, None, 4, dtype, activate)
    rng = np.random.default_rng(42)
    feeds = [rng.uniform(-1, 1, _run_shape(streams)).astype(dtype), rng.uniform(-1, 1, _run_shape(block)).astype(dtype), rng.uniform(0, 1, _run_shape(gate)).astype(dtype)]
    actual, expected = model_runner.run_sample(model, feeds)
    _compare(actual, expected, dtype)
