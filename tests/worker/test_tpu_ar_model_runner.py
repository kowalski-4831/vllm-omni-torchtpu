# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for src/vllm_omni_torchtpu/worker/tpu_ar_model_runner.py."""

from collections.abc import Iterator
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import Qwen3OmniMoeAudioEncoderConfig
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.attention import mm_encoder_attention
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.ops.vit_attn_wrappers import torch_sdpa_wrapper
from vllm_omni.config import OmniModelConfig
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeAudioEncoder,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

from tests.omni_test_utils import restore_class_attrs
from vllm_omni_torchtpu.patches.qwen3omni_thinker import maybe_patch_qwen3_omni_thinker
from vllm_omni_torchtpu.worker.tpu_ar_model_runner import (
    TPUARModelRunner,
    _reachable_audio_buckets,
)


def _stage_config(**fields: Any) -> OmniModelConfig:
    defaults = dict(
        model_arch_config=SimpleNamespace(
            architectures=["Qwen3OmniMoeForConditionalGeneration"]
        ),
        model_stage="thinker",
        stage_id=0,
        requires_full_payload_input=False,
        custom_process_next_stage_input_func=None,
        stage_connector_config=None,
    )
    config = OmniModelConfig.__new__(OmniModelConfig)
    for name, value in {**defaults, **fields}.items():
        object.__setattr__(config, name, value)
    return config


@pytest.fixture(autouse=True)
def _stub_tpu_model_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_init(self: Any, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.speculative_config = vllm_config.speculative_config
        self.enforce_eager = bool(getattr(self.model_config, "enforce_eager", False))

    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_init)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.maybe_patch_qwen3_omni_thinker",
        lambda *_, **__: False,
    )


@pytest.fixture
def tpu_ar_model_runner(request: pytest.FixtureRequest) -> TPUARModelRunner:
    model_config = getattr(request, "param", None)
    if model_config is None:
        model_config = _stage_config()
    vllm_config = SimpleNamespace(
        model_config=model_config,
        speculative_config=None,
    )
    return TPUARModelRunner(
        vllm_config,
        torch.device("tpu"),
        profiler_rank=0,
        profiler_world_size=1,
    )


class _StageModel:
    def __init__(
        self,
        result: Any,
        *,
        has_preprocess: bool = False,
        has_postprocess: bool = False,
    ):
        self.result = result
        self.has_preprocess = has_preprocess
        self.has_postprocess = has_postprocess
        self.wrapped: list[Any] = []
        self.kwargs: dict[str, Any] = {}

    def __call__(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.result

    def make_omni_output(self, model_outputs: Any, **kwargs: Any) -> OmniOutput:
        self.wrapped.append(model_outputs)
        hidden = model_outputs[0] if isinstance(model_outputs, tuple) else model_outputs
        return OmniOutput(text_hidden_states=hidden, multimodal_outputs={"embed": {}})


@pytest.mark.parametrize(
    ("tpu_ar_model_runner", "expected"),
    [
        (_stage_config(model_stage="thinker", stage_id=0), ("thinker", 0)),
        (SimpleNamespace(architectures=[]), (None, None)),
    ],
    indirect=["tpu_ar_model_runner"],
    ids=["omni_stage_config", "plain_vllm_config"],
)
def test_tpu_ar_model_runner_stage_metadata(
    tpu_ar_model_runner: TPUARModelRunner,
    expected: tuple[str | None, int | None],
) -> None:
    assert (tpu_ar_model_runner.model_stage, tpu_ar_model_runner.stage_id) == expected


@pytest.mark.parametrize(
    ("model_config", "speculative_config", "match"),
    [
        (
            _stage_config(
                custom_process_next_stage_input_func="pkg.mod.thinker2talker"
            ),
            None,
            "connectors",
        ),
        (
            _stage_config(),
            SimpleNamespace(method="eagle3"),
            "speculative_config",
        ),
    ],
    ids=["connectors", "speculative_config"],
)
def test_tpu_ar_model_runner_init_rejects_unsupported_config(
    model_config: Any,
    speculative_config: Any,
    match: str,
) -> None:
    vllm_config = SimpleNamespace(
        model_config=model_config,
        speculative_config=speculative_config,
    )
    with pytest.raises(NotImplementedError, match=match):
        TPUARModelRunner(
            vllm_config,
            torch.device("tpu"),
            profiler_rank=0,
            profiler_world_size=1,
        )


@pytest.mark.parametrize(
    ("has_preprocess", "has_postprocess", "error_match"),
    [
        (False, False, None),
        (True, False, "has_preprocess"),
        (False, True, "has_postprocess"),
        (True, True, "has_preprocess, has_postprocess"),
    ],
    ids=["thinker", "preprocess_only", "postprocess_only", "talker_both"],
)
def test_load_model_checks_per_step_hook_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    has_preprocess: bool,
    has_postprocess: bool,
    error_match: str | None,
) -> None:
    model = _StageModel(
        torch.zeros(1, 4),
        has_preprocess=has_preprocess,
        has_postprocess=has_postprocess,
    )
    monkeypatch.setattr(
        TPUModelRunner,
        "load_model",
        lambda self: setattr(self, "model", model),
    )
    if error_match is None:
        tpu_ar_model_runner.load_model()
        assert tpu_ar_model_runner.get_model() is model
    else:
        with pytest.raises(NotImplementedError, match=error_match):
            tpu_ar_model_runner.load_model()


@pytest.mark.parametrize("enforce_eager", [False, True])
def test_load_model_forwards_enforce_eager_to_thinker_patch(
    monkeypatch: pytest.MonkeyPatch,
    enforce_eager: bool,
) -> None:
    seen: list[tuple[Any, bool]] = []

    def _record_patch(archs: Any, *, enforce_eager: bool = False) -> bool:
        seen.append((archs, enforce_eager))
        return False

    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.maybe_patch_qwen3_omni_thinker",
        _record_patch,
    )
    model = _StageModel(torch.zeros(1, 4))
    monkeypatch.setattr(
        TPUModelRunner,
        "load_model",
        lambda self: setattr(self, "model", model),
    )
    vllm_config = SimpleNamespace(
        model_config=_stage_config(enforce_eager=enforce_eager),
        speculative_config=None,
    )
    runner = TPUARModelRunner(
        vllm_config,
        torch.device("tpu"),
        profiler_rank=0,
        profiler_world_size=1,
    )
    runner.load_model()
    assert seen == [(["Qwen3OmniMoeForConditionalGeneration"], enforce_eager)]


_HIDDEN = torch.arange(8.0).reshape(2, 4)
_AUX = torch.ones(2, 4)
_STAGED = (_HIDDEN, {"layer_0": torch.zeros(2, 4)})
_INTERMEDIATE = IntermediateTensors({"hidden_states": _HIDDEN})


class _PlainVllmModel:
    def __init__(self, result: Any) -> None:
        self.result = result

    def __call__(self, **kwargs: Any) -> Any:
        return self.result


@pytest.mark.parametrize(
    ("raw_output", "intermediate_tensors", "expected_out", "expected_wrapped"),
    [
        (_HIDDEN, None, _HIDDEN, [_HIDDEN]),
        ([_HIDDEN], None, _HIDDEN, [_HIDDEN]),
        (_STAGED, None, _HIDDEN, [_STAGED]),
        (OmniOutput(text_hidden_states=_HIDDEN), None, _HIDDEN, []),
        (_INTERMEDIATE, _INTERMEDIATE, _INTERMEDIATE, []),
    ],
    ids=[
        "tensor",
        "single_elem_list",
        "staged_tuple",
        "omni_output",
        "intermediate_tensors",
    ],
)
def test_forward_model_normalizes_stage_outputs(
    tpu_ar_model_runner: TPUARModelRunner,
    raw_output: Any,
    intermediate_tensors: IntermediateTensors | None,
    expected_out: Any,
    expected_wrapped: list[Any],
) -> None:
    ids, pos = torch.tensor([1, 2]), torch.tensor([0, 1])
    model = _StageModel(raw_output)
    tpu_ar_model_runner.model = model

    out, aux = tpu_ar_model_runner.forward_model(
        ids, pos, intermediate_tensors=intermediate_tensors
    )
    assert out is expected_out
    assert aux is None
    assert model.wrapped == expected_wrapped
    if intermediate_tensors is None:
        assert "intermediate_tensors" not in model.kwargs
    else:
        assert model.kwargs["intermediate_tensors"] is intermediate_tensors


@pytest.mark.parametrize(
    ("raw_output", "expected_out", "expected_aux"),
    [
        (_HIDDEN, _HIDDEN, None),
        ([_HIDDEN], _HIDDEN, None),
        ((_HIDDEN, _AUX), _HIDDEN, _AUX),
        (_INTERMEDIATE, _INTERMEDIATE, None),
    ],
    ids=["tensor", "single_elem_list", "draft_aux_tuple", "intermediate_tensors"],
)
def test_forward_model_supports_plain_vllm_models(
    tpu_ar_model_runner: TPUARModelRunner,
    raw_output: Any,
    expected_out: Any,
    expected_aux: Any,
) -> None:
    ids, pos = torch.tensor([1, 2]), torch.tensor([0, 1])
    tpu_ar_model_runner.model = _PlainVllmModel(raw_output)

    out, aux = tpu_ar_model_runner.forward_model(ids, pos)
    assert out is expected_out
    assert aux is expected_aux


_TINY_AUDIO_CONFIG = Qwen3OmniMoeAudioEncoderConfig(
    num_mel_bins=128,
    d_model=32,
    encoder_layers=2,
    encoder_attention_heads=4,
    encoder_ffn_dim=64,
    downsample_hidden_size=16,
    output_dim=32,
    n_window=50,
    n_window_infer=400,
)


@pytest.fixture(scope="module")
def tiny_audio_encoder(omni_ctx: None) -> Iterator[Qwen3OmniMoeAudioEncoder]:
    """Build a tiny real Qwen3OmniMoeAudioEncoder running native ops on CPU."""
    torch.manual_seed(0)
    enc = Qwen3OmniMoeAudioEncoder(_TINY_AUDIO_CONFIG).eval()
    for module in enc.modules():
        if isinstance(module, CustomOp):
            module._forward_method = module.forward_native
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mm_encoder_attention, "vit_torch_sdpa_wrapper", torch_sdpa_wrapper)
        yield enc


@pytest.mark.parametrize(
    ("max_audio_tokens", "expected"),
    [
        (0, ()),
        (104, (8,)),
        (105, (8, 16)),
        (416, (8, 16, 32)),
        (512, (8, 16, 32, 64)),
        (832, (8, 16, 32, 64)),
        (833, (8, 16, 32, 64, 128)),
        (8192, (8, 16, 32, 64, 128)),
    ],
)
def test_reachable_audio_buckets_respects_token_budget(
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    max_audio_tokens: int,
    expected: tuple[int, ...],
) -> None:
    assert _reachable_audio_buckets(tiny_audio_encoder, max_audio_tokens) == expected


@pytest.mark.parametrize("wrapped", [False, True], ids=["standalone", "wrapped_stage0"])
@pytest.mark.parametrize(
    ("mm_budget_tokens", "max_model_len", "expected_buckets"),
    [
        (512, 8192, [8, 16, 32, 64]),
        (None, 416, [8, 16, 32]),
        (8192, 8192, [8, 16, 32, 64, 128]),
    ],
    ids=["mm_budget_512", "scheduler_cap_model_len_416", "all_5_buckets"],
)
@torch.no_grad()
def test_capture_model_precompiles_reachable_audio_buckets(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    wrapped: bool,
    mm_budget_tokens: int | None,
    max_model_len: int,
    expected_buckets: list[int],
) -> None:
    events: list[str] = []
    seen_buckets: list[int] = []
    monkeypatch.setattr(
        TPUModelRunner,
        "capture_model",
        lambda self: events.append("super_capture"),
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.set_torch_threads_for_runtime",
        lambda: events.append("set_threads"),
    )

    def _precompile_timed(label: str) -> Any:
        events.append(f"timed:{label}")
        return nullcontext()

    mm_config = SimpleNamespace(get_limit_per_prompt=lambda _m: 1)
    tpu_ar_model_runner._pp_is_first = True
    tpu_ar_model_runner._precompile_timed = _precompile_timed
    tpu_ar_model_runner.model_config = _stage_config(
        max_model_len=max_model_len,
        multimodal_config=mm_config,
    )
    tpu_ar_model_runner.mm_budget = (
        SimpleNamespace(get_encoder_budget=lambda: mm_budget_tokens)
        if mm_budget_tokens is not None
        else None
    )
    tpu_ar_model_runner.scheduler_config = SimpleNamespace(
        max_num_encoder_input_tokens=4096
    )

    with restore_class_attrs(
        Qwen3OmniMoeAudioEncoder, ("forward", "_tpu_enforce_eager")
    ):
        maybe_patch_qwen3_omni_thinker(["Qwen3OmniMoeForConditionalGeneration"])
        thinker = SimpleNamespace(audio_tower=tiny_audio_encoder)
        tpu_ar_model_runner.model = (
            SimpleNamespace(thinker=thinker) if wrapped else thinker
        )
        handle = tiny_audio_encoder.conv2d1.register_forward_pre_hook(
            lambda _m, inp: seen_buckets.append(int(inp[0].shape[0]))
        )
        try:
            tpu_ar_model_runner.capture_model()
        finally:
            handle.remove()

    assert events == [
        "super_capture",
        "set_threads",
        "timed:multimodal audio encoder",
    ]
    assert seen_buckets == expected_buckets


@pytest.mark.parametrize(
    "skip_reason",
    [
        "enforce_eager",
        "not_pp_first",
        "no_audio_encoder",
        "talker_thinker_none",
        "unpatched_audio_encoder",
        "audio_disabled",
        "zero_budget",
    ],
)
@torch.no_grad()
def test_capture_model_skips_audio_warmup_when_not_applicable(
    monkeypatch: pytest.MonkeyPatch,
    tpu_ar_model_runner: TPUARModelRunner,
    tiny_audio_encoder: Qwen3OmniMoeAudioEncoder,
    skip_reason: str,
) -> None:
    events: list[str] = []
    seen_buckets: list[int] = []
    monkeypatch.setattr(
        TPUModelRunner,
        "capture_model",
        lambda self: events.append("super_capture"),
    )
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.set_torch_threads_for_runtime",
        lambda: events.append("set_threads"),
    )

    mm_limit = 0 if skip_reason == "audio_disabled" else 1
    mm_config = SimpleNamespace(get_limit_per_prompt=lambda _m: mm_limit)
    tpu_ar_model_runner.enforce_eager = skip_reason == "enforce_eager"
    tpu_ar_model_runner._pp_is_first = skip_reason != "not_pp_first"
    tpu_ar_model_runner._precompile_timed = lambda _label: nullcontext()
    tpu_ar_model_runner.model_config = _stage_config(
        max_model_len=8192,
        multimodal_config=mm_config,
    )
    budget = 0 if skip_reason == "zero_budget" else 2048
    tpu_ar_model_runner.mm_budget = SimpleNamespace(get_encoder_budget=lambda: budget)
    tpu_ar_model_runner.scheduler_config = SimpleNamespace(
        max_num_encoder_input_tokens=4096
    )

    with restore_class_attrs(
        Qwen3OmniMoeAudioEncoder, ("forward", "_tpu_enforce_eager")
    ):
        if skip_reason != "unpatched_audio_encoder":
            maybe_patch_qwen3_omni_thinker(["Qwen3OmniMoeForConditionalGeneration"])
        if skip_reason == "no_audio_encoder":
            tpu_ar_model_runner.model = SimpleNamespace()
        elif skip_reason == "talker_thinker_none":
            tpu_ar_model_runner.model = SimpleNamespace(thinker=None)
        else:
            tpu_ar_model_runner.model = SimpleNamespace(
                thinker=SimpleNamespace(audio_tower=tiny_audio_encoder)
            )
        handle = tiny_audio_encoder.conv2d1.register_forward_pre_hook(
            lambda _m, inp: seen_buckets.append(int(inp[0].shape[0]))
        )
        try:
            tpu_ar_model_runner.capture_model()
        finally:
            handle.remove()

    assert events == ["super_capture"]
    assert seen_buckets == []
