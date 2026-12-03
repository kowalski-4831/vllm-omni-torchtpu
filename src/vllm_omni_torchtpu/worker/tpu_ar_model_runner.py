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
"""TPU model runner for autoregressive vLLM-Omni stages."""

from typing import Any

import torch
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import set_torch_threads_for_runtime
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    needs_omni_connector,
)
from vllm_torchtpu.utils import synchronize_tensors

from vllm_omni_torchtpu.patches.qwen3omni_thinker import (
    _AUDIO_CHUNK_BUCKETS,
    _padded_audio_forward,
    maybe_patch_qwen3_omni_thinker,
)
from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner

# Model capability flags that ``GPUARModelRunner`` reads (through
# ``_model_omni_flag``) to drive the per-step preprocess / postprocess hooks.
# vLLM-Omni models set them in ``__init__``: the Qwen3-Omni thinker sets both
# to False, the talker sets both to True.
_UNSUPPORTED_HOOK_FLAGS = ("has_preprocess", "has_postprocess")


def _get_audio_encoder(model: Any) -> Any | None:
    """Return the Thinker audio encoder if present on ``model`` or ``model.thinker``."""
    thinker = getattr(model, "thinker", None)
    target = thinker if thinker is not None else model
    return getattr(target, "audio_tower", None)


def _reachable_audio_buckets(
    audio_tower: Any, max_audio_tokens: int
) -> tuple[int, ...]:
    """Return static audio buckets reachable within ``max_audio_tokens``."""
    if max_audio_tokens <= 0:
        return ()
    window_size = audio_tower.n_window * 2
    tokens_per_chunk = int(
        torch.as_tensor(
            audio_tower._get_cnn_output_lengths(
                torch.tensor([window_size], dtype=torch.long, device="cpu")
            )
        ).item()
    )
    if tokens_per_chunk <= 0:
        return _AUDIO_CHUNK_BUCKETS
    max_chunks = cdiv(max_audio_tokens, tokens_per_chunk)
    last_bucket = next(
        (b for b in _AUDIO_CHUNK_BUCKETS if max_chunks <= b),
        _AUDIO_CHUNK_BUCKETS[-1],
    )
    return tuple(b for b in _AUDIO_CHUNK_BUCKETS if b <= last_bucket)


@torch.no_grad()
def _precompile_audio_encoder(audio_tower: Any, buckets: tuple[int, ...]) -> None:
    """Warm each static audio encoder bucket with zero host-side mel features."""
    dtype = audio_tower.conv2d1.weight.dtype
    window_size = audio_tower.n_window * 2
    for bucket_chunks in buckets:
        num_frames = bucket_chunks * window_size
        dummy_feats = torch.zeros(
            (audio_tower.num_mel_bins, num_frames),
            device="cpu",
            dtype=dtype,
        )
        dummy_lens = torch.tensor([num_frames], device="cpu", dtype=torch.long)
        out = audio_tower(dummy_feats, dummy_lens)
        if out.device.type == "tpu":
            synchronize_tensors(out)


class TPUARModelRunner(OmniTPUModelRunner, OmniConnectorModelRunnerMixin):
    """TPU runner for autoregressive stages; counterpart of ``GPUARModelRunner``.

    Serves stages that vLLM's own execute-and-sample loop covers, which is
    what the Qwen3-Omni thinker-only pipeline needs. What ``GPUARModelRunner``
    adds on top of that loop is refused with ``NotImplementedError`` rather
    than approximated, each where it can first be seen:

    - at construction, a stage config that needs inter-stage connectors
      (``needs_omni_connector``): every stage of a multi-stage pipeline sends
      or receives payloads through them, and they are not wired on TPU;
    - at construction, speculative decoding (``speculative_config``): draft-model
      auxiliary hidden states are not verified or wired on ``TPUARModelRunner``;
    - at ``load_model``, a model that declares the per-step
      ``preprocess`` / ``postprocess`` hooks (``has_preprocess`` /
      ``has_postprocess``): the talker path, which runs multi-token
      prediction around every step.

    ``OmniConnectorModelRunnerMixin`` sits on this leaf, as upstream, so the
    connector methods have their home when the multi-stage work lands.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if needs_omni_connector(self.model_config):
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}) needs inter-stage Omni "
                "connectors, which are not wired on TPU yet. Run the thinker-only "
                "pipeline (qwen3_omni_moe_thinking.yaml) or another single-stage "
                "deployment."
            )
        if self.speculative_config is not None:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): speculative decoding "
                "(speculative_config) is not supported by TPUARModelRunner yet."
            )

    def load_model(self) -> None:
        """Load the stage model, then refuse one whose hooks nobody would call."""
        maybe_patch_qwen3_omni_thinker(
            self.model_config.architectures,
            enforce_eager=self.enforce_eager,
        )
        super().load_model()
        model = self.get_model()
        has_unsupported_flags = [
            flag
            for flag in _UNSUPPORTED_HOOK_FLAGS
            if bool(getattr(model, flag, False))
        ]
        if len(has_unsupported_flags) > 0:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): "
                f"{type(model).__name__} declares {', '.join(has_unsupported_flags)}, "
                "so it relies on the per-step preprocess/postprocess hooks (the "
                "talker's multi-token prediction), which TPUARModelRunner does not "
                "run yet."
            )

    def capture_model(self) -> None:
        """Precompile backbone and reachable static audio encoder buckets on TPU.

        Warms only the patched audio encoder buckets when an audio encoder is
        present on the loaded stage model (skipping Talker and non-audio stages
        automatically). Text embeddings and the decoder backbone are already
        precompiled by ``super().capture_model()``.
        """
        super().capture_model()
        if self.enforce_eager or not self._pp_is_first:
            return
        audio_tower = _get_audio_encoder(self.model)
        if audio_tower is None or getattr(audio_tower, "_tpu_enforce_eager", False):
            return
        forward_fn = getattr(audio_tower.forward, "__func__", audio_tower.forward)
        if forward_fn is not _padded_audio_forward:
            return
        mm_config = getattr(self.model_config, "multimodal_config", None)
        if mm_config is not None and mm_config.get_limit_per_prompt("audio") == 0:
            return
        max_audio_tokens = (
            self.mm_budget.get_encoder_budget()
            if self.mm_budget is not None
            else self.scheduler_config.max_num_encoder_input_tokens
        )
        max_model_len = getattr(self.model_config, "max_model_len", None)
        if max_model_len is not None:
            max_audio_tokens = min(max_audio_tokens, max_model_len)
        buckets = _reachable_audio_buckets(audio_tower, max_audio_tokens)
        if not buckets:
            return
        # TODO: remove once vllm-torchtpu-core includes vllm-torchtpu#2823
        # (which moves runtime thread setup into TPUWorker.load_model).
        set_torch_threads_for_runtime()
        with self._precompile_timed("multimodal audio encoder"):
            _precompile_audio_encoder(audio_tower, buckets)

    def forward_model(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> tuple[torch.Tensor | IntermediateTensors, torch.Tensor | None]:
        """Run the stage model and return ``(hidden_states, aux_hidden_states)``.

        vLLM-Omni's runner (``OmniGPUModelRunner._model_forward``) normalises
        whatever an Omni stage model returns through ``model.make_omni_output``
        into an ``OmniOutput``: the text hidden states to sample from plus the
        multimodal sidecar the next stage consumes. ``TPUModelRunner.forward_model``
        instead unwraps by shape, for vLLM's ``(hidden_states,
        aux_hidden_states)`` draft-model convention, which an ``OmniOutput``
        (a four-field NamedTuple) or a staged thinker's ``(hidden_states,
        captured_layers)`` would match by accident. This override applies the
        Omni contract when ``make_omni_output`` is present (pipeline-parallel
        ``IntermediateTensors`` pass through, everything else goes through
        ``make_omni_output`` and only ``text_hidden_states`` continues; the
        sidecar is dropped because ``__init__`` refuses multi-stage configs),
        and falls back to ``TPUModelRunner.forward_model``'s unwrapping for
        plain vLLM models that do not define ``make_omni_output``.
        """
        kwargs: dict[str, Any] = {}
        if intermediate_tensors is not None:
            kwargs["intermediate_tensors"] = intermediate_tensors
        out = self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if isinstance(out, IntermediateTensors):
            return out, None
        # @support_torch_compile may hand a single tensor back as a 1-element
        # list or tuple; the same unwrap as TPUModelRunner.forward_model.
        if isinstance(out, (list, tuple)) and len(out) == 1:
            out = out[0]
        if isinstance(out, OmniOutput):
            return out.text_hidden_states, None
        make_omni_output = getattr(self.model, "make_omni_output", None)
        if callable(make_omni_output):
            omni_out = make_omni_output(out)
            return omni_out.text_hidden_states, None
        if isinstance(out, (list, tuple)) and len(out) == 2:
            return out[0], out[1]
        return out, None
