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
"""DSpark speculative decoding for TPU.

DSpark is semi-autoregressive parallel drafting: one DFlash-style parallel
block forward (anchor + noise tokens, non-causal within the block, context
KV precomputed from the target's aux hidden states), followed by a
lightweight sequential Markov head that biases each position's draft logits
on the previously sampled token. Upstream implements DSparkSpeculator as a
small DFlashSpeculator subclass; this proposer mirrors that on top of the
TPU DFlashProposer.

Dense-checkpoint layout (``sample_from_anchor`` absent or true, as in
upstream DSparkSpeculator): the query block is K tokens — the anchor is the
FIRST prediction position and every slot predicts the NEXT token — versus
DFlash's 1 + K (anchor is bonus only). Speculators-format checkpoints set
``sample_from_anchor=False`` and keep the DFlash layout.

Supports both greedy draft sampling (argmax + d2t remap) and opt-in exact
probabilistic drafting (``TPU_DSPARK_PROBABILISTIC_DRAFT=1``) that returns
per-step draft distributions ``q`` for Leviathan rejection sampling
(``u * q(x) < p(x)``). Adaptive verification scores the drafts with the
checkpoint's confidence head (``adaptive_verification.py``).
"""

from __future__ import annotations

import os
from typing import NamedTuple

import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.forward_context import set_forward_context

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import TEMPERATURE_EPS
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import apply_top_k_top_p
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    set_vllm_model_wrapper_context,
)
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


class DraftConfidences(NamedTuple):
    """One proposal's per-chunk ``[rows, K]`` acceptance confidences at the
    chunk's bucketed rows, and each chunk's ``(start_index, num_reqs)`` span
    of the input batch."""

    chunks: list[torch.Tensor]
    spans: list[tuple[int, int]]


class DraftProbs(NamedTuple):
    """Fixed-shape ``[bank_rows, K, vocab_size]`` float32 draft probability
    distributions from the previous proposal, paired with the host
    ``req_id -> bank_row`` map for exact Leviathan rejection sampling."""

    bank: torch.Tensor
    req_id_to_row: dict[str, int]
    num_spec_tokens: int


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _pad_draft_probs_bank(probs: torch.Tensor, bank_rows: int) -> torch.Tensor:
    pad_rows = bank_rows - probs.shape[0]
    if pad_rows <= 0:
        return probs
    return F.pad(probs, (0, 0, 0, 0, 0, pad_rows))


class DSparkProposer(DFlashProposer):
    def __init__(self, runner, vllm_config: VllmConfig):
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        hf_config = speculative_config.draft_model_config.hf_config
        hf_dict = hf_config.to_dict() if hasattr(hf_config, "to_dict") else {}

        super().__init__(runner, vllm_config)

        # Same key/default as upstream DSparkSpeculator: dense checkpoints
        # omit it (-> True); the speculators converter writes it explicitly.
        self.sample_from_anchor = bool(hf_dict.get("sample_from_anchor", True))
        K = self.speculative_config.num_speculative_tokens
        # vLLM 0.29 drafting options this proposer does not implement yet. They
        # are ignored, not rejected: drafting stays greedy over a fixed block.
        spec = self.speculative_config
        if spec.draft_sample_method != "greedy" or spec.dspark_draft_topk is not None:
            logger.warning(
                "DSpark on TPU does not support draft_sample_method=%r, "
                "dspark_draft_topk=%s; ignoring them and using greedy drafting "
                "of a fixed block.",
                spec.draft_sample_method,
                spec.dspark_draft_topk,
            )
        # Whether the compiled draft step scores its drafts; it traces against
        # this. Set by load_model once the checkpoint's heads are known.
        self.use_confidence_head = False
        self._draft_confidences: DraftConfidences | None = None
        # Probabilistic DSpark drafting (exact Leviathan sampling for temp > 0).
        self._probabilistic_draft_requested: bool = bool(
            tpu_envs.TPU_DSPARK_PROBABILISTIC_DRAFT
            or spec.draft_sample_method == "probabilistic"
        )
        self._probabilistic_draft_topp: bool = bool(
            tpu_envs.TPU_DSPARK_PROBABILISTIC_DRAFT_TOPP
        )
        self._probabilistic_draft_enabled: bool = False
        self._pending_draft_probs: list[tuple[torch.Tensor, int, int]] | None = None
        self._draft_probs: DraftProbs | None = None
        # Optional `(v_start, v_end)` vocab slice for opt-in TP-sharded Markov
        # greedy argmax; resolved once in load_model() outside torch.compile.
        self._tp_sharded_markov_span: tuple[int, int] | None = None
        self._tp_sharded_markov_w2: torch.Tensor | None = None
        # The query block follows K, not the block length the checkpoint was
        # trained at; upstream vLLM likewise only enforces K == block for
        # Qwen3-Omni DSpark. The checkpoint's block is a query-block length in
        # both layouts (K for dense, 1 + K for speculators-format), so compare
        # it to block_size rather than K. In-block attention is non-causal, so
        # a mismatch shifts every slot's hidden state, not just the slots past
        # the trained length: outputs stay exact (the target verifies), but
        # acceptance can drop at every position.
        trained_block = hf_dict.get("dspark_block_size") or hf_dict.get("block_size")
        if trained_block is not None and int(trained_block) != self.block_size:
            logger.warning(
                "DSpark: num_speculative_tokens=%d gives a %d-token query "
                "block, but the checkpoint was trained with block size %s; "
                "every draft slot is out of the training distribution, so "
                "check the acceptance rate.",
                K,
                self.block_size,
                trained_block,
            )
        logger.info("DSpark: sample_from_anchor=%s, K=%d.", self.sample_from_anchor, K)

    # A reduced-vocab DSpark checkpoint carries its own lm_head
    # ([draft_vocab, hidden] plus a d2t remap) and possibly its own
    # embed_tokens; force-sharing the target's would clobber them. Honor the
    # has_own_embed_tokens / has_own_lm_head flags the loader sets (upstream
    # load_dspark_model does the same via _should_share).
    _force_share_target_embeddings = False

    def _query_block_size(self, K: int) -> int:
        # Dense layout: K query tokens (anchor + K-1 noise), every slot
        # predicts the next token. Speculators-format checkpoints keep the
        # DFlash 1 + K layout.
        return K if self.sample_from_anchor else K + 1

    def load_model(self, target_model) -> None:
        super().load_model(target_model)
        for attr in (
            "compute_draft_logits",
            "markov_embed",
            "markov_bias",
            "map_draft_to_target",
            "has_own_lm_head",
            "has_own_embed_tokens",
        ):
            if not hasattr(self.draft_model, attr):
                raise RuntimeError(
                    f"DSpark draft model lacks {attr}(); expected a "
                    "Qwen3DSpark/Gemma4DSpark-family model."
                )
        if self.speculative_config.enable_adaptive_verification:
            assert self.draft_model is not None
            # Every DSpark backbone declares confidence_head, None when the
            # checkpoint has none; upstream DSparkSpeculator reads it alike.
            self.use_confidence_head = (
                self.draft_model.model.confidence_head is not None
            )
            if not self.use_confidence_head:
                # TODO: estimate confidences from the draft logits, as
                # upstream's OnlineAcceptanceEstimator does without a head.
                logger.warning(
                    "Adaptive verification needs the DSpark checkpoint's "
                    "confidence head, which %s does not provide; verifying "
                    "every draft.",
                    type(self.draft_model).__name__,
                )
        self._tp_sharded_markov_span = self._detect_tp_sharded_markov_span()
        if self._tp_sharded_markov_span is not None:
            v_start, v_end = self._tp_sharded_markov_span
            self._tp_sharded_markov_w2 = (
                self.draft_model.model.markov_head.markov_w2.weight[v_start:v_end]
                .detach()
                .contiguous()
            )
            logger.info(
                "DSpark: enabled opt-in TP-sharded Markov greedy argmax (vocab shard [%d:%d]).",
                v_start,
                v_end,
            )
        if self._probabilistic_draft_requested:
            draft_hf = self.speculative_config.draft_model_config.hf_config
            d2t = getattr(self.draft_model, "d2t", None)
            if d2t is None and hasattr(self.draft_model, "model"):
                d2t = getattr(self.draft_model.model, "d2t", None)
            draft_vocab = int(
                getattr(draft_hf, "draft_vocab_size", 0) or self.runner.vocab_size
            )
            if (
                d2t is None
                and draft_vocab == int(self.runner.vocab_size)
                and self._tp_sharded_markov_span is None
            ):
                self._probabilistic_draft_enabled = True
                logger.info(
                    "DSpark: enabled exact probabilistic drafting "
                    "(vocab=%d, top_p=%s, K=%d).",
                    draft_vocab,
                    self._probabilistic_draft_topp,
                    self.speculative_config.num_speculative_tokens,
                )
            else:
                logger.warning(
                    "DSpark: probabilistic drafting requested but unavailable "
                    "(d2t=%s, draft_vocab=%d, target_vocab=%d, tp_sharded_markov=%s); "
                    "falling back to greedy drafting.",
                    d2t is not None,
                    draft_vocab,
                    int(self.runner.vocab_size),
                    self._tp_sharded_markov_span is not None,
                )

    def can_probabilistic_draft(self) -> bool:
        return self._probabilistic_draft_enabled and self.draft_model is not None

    def _prob_bank_rows(self) -> int:
        buckets = self.draft_forward_buckets()
        max_draft_reqs = max(buckets) // self.block_size if buckets else 0
        return max(int(self.runner.max_num_reqs), int(max_draft_reqs))

    def take_draft_probs(self) -> DraftProbs | None:
        """Consume and clear the previous proposal's draft_probs bank."""
        probs, self._draft_probs = self._draft_probs, None
        return probs

    def _detect_tp_sharded_markov_span(self) -> tuple[int, int] | None:
        """Return `(v_start, v_end)` when explicitly opted in via
        `TPU_DSPARK_TP_SHARDED_MARKOV=1`, draft lm_head is TP-sharded without
        vocab padding, and markov_w2 is a replicated dense weight we can slice
        locally per TP rank. Disabled by default (full-vocab Markov is ~2.4 ms
        on P=64 and avoids TP-rank graph divergence)."""
        if (
            os.environ.get("TPU_DSPARK_TP_SHARDED_MARKOV", "0") != "1"
            or self._draft_replicated
            or self.draft_model is None
        ):
            return None
        lm_head = getattr(self.draft_model, "lm_head", None)
        lp = getattr(self.draft_model, "logits_processor", None)
        self_model = getattr(self.draft_model, "model", None)
        markov_head = (
            getattr(self_model, "markov_head", None) if self_model is not None else None
        )
        markov_w2 = (
            getattr(markov_head, "markov_w2", None)
            if markov_head is not None
            else None
        )
        w2_weight = getattr(markov_w2, "weight", None) if markov_w2 is not None else None
        shard_indices = (
            getattr(lm_head, "shard_indices", None) if lm_head is not None else None
        )
        if (
            lm_head is None
            or getattr(lm_head, "tp_size", 1) <= 1
            or getattr(lm_head, "bias", None) is not None
            or lp is None
            or getattr(lp, "scale", 1.0) != 1.0
            or getattr(lp, "soft_cap", None) is not None
            or getattr(lp, "org_vocab_size", 0) != getattr(lp, "vocab_size", -1)
            or not hasattr(lp, "_apply_head")
            or shard_indices is None
            or shard_indices.num_org_elements != shard_indices.num_elements_padded
            or markov_w2 is None
            or getattr(markov_w2, "tp_size", 1) != 1
            or getattr(markov_w2, "bias", None) is not None
            or not isinstance(w2_weight, torch.Tensor)
            or w2_weight.ndim != 2
            or getattr(markov_w2, WEIGHT_FLIPPED_ATTR, False)
            or hasattr(markov_w2, "weight_scale")
            or hasattr(markov_w2, "weight_scale_inv")
            or w2_weight.shape[0] != getattr(lp, "org_vocab_size", -1)
        ):
            return None
        v_start = int(shard_indices.org_vocab_start_index)
        v_end = int(shard_indices.org_vocab_end_index)
        if not (0 <= v_start < v_end <= w2_weight.shape[0]):
            return None
        return (v_start, v_end)

    def _observe_draft_aux(
        self, aux: torch.Tensor, chunk_index: int, chunk: DraftChunkInputs
    ) -> None:
        if not self.use_confidence_head:
            return
        if chunk_index == 0:
            self._draft_confidences = DraftConfidences([], [])
        confidences = self._draft_confidences
        assert confidences is not None
        confidences.chunks.append(aux)
        confidences.spans.append((chunk.start_index, chunk.num_reqs))

    def take_draft_confidences(self) -> DraftConfidences | None:
        """The last proposal's confidences; None once taken."""
        confidences, self._draft_confidences = self._draft_confidences, None
        return confidences

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dflash_forward_and_sample(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Backbone forward + sequential greedy Markov sampling, in-graph.

        Dense layout: every query slot predicts the token at its position + 1,
        so all block_size slots are sampled (DFlash samples only the mask
        slots). Bonus-anchor layout: the anchor is a pure bonus token, so only
        the K mask slots (1..block_size-1) are sampled. Either way the Markov
        chain seeds from the anchor input id and runs a static K-iteration
        loop: embedding gather + rank-r bias + argmax.

        With ``use_confidence_head`` the second output is each sampled slot's
        acceptance confidence ``[padded_num_reqs, K]`` instead of the hidden
        states. A slot's confidence reads its hidden state and the previous
        token, never the token it drafts.
        """
        assert self.draft_model is not None
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]

        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        draft_tokens = []
        markov_embeds = []
        sample_start = 0 if self.sample_from_anchor else 1

        # Opt-in TP-sharded greedy Markov argmax path (resolved once in load_model).
        if (
            self._tp_sharded_markov_span is not None
            and self._tp_sharded_markov_w2 is not None
        ):
            v_start, v_end = self._tp_sharded_markov_span
            shard_size = v_end - v_start
            lm_head = self.draft_model.lm_head
            lp = self.draft_model.logits_processor
            w2_shard = self._tp_sharded_markov_w2
            local_logits = lp._apply_head(lm_head, valid_hidden, None)
            local_logits_3d = local_logits.view(
                padded_num_reqs, block_size, local_logits.shape[-1]
            )
            tp_group = get_tp_group()
            for i in range(sample_start, block_size):
                markov_embed = self.draft_model.markov_embed(prev)
                local_bias = F.linear(markov_embed, w2_shard)
                local_val, local_idx = (local_logits_3d[:, i] + local_bias).max(dim=-1)
                all_vals = tp_group.all_gather(
                    local_val.to(torch.float32).unsqueeze(0).contiguous(), dim=0
                )
                all_ids = tp_group.all_gather(
                    local_idx.to(torch.int32).unsqueeze(0).contiguous(), dim=0
                )
                best_rank = all_vals.argmax(dim=0)
                best_local = all_ids.gather(0, best_rank.unsqueeze(0)).squeeze(0)
                draft_id = (
                    best_rank.to(torch.int64) * shard_size + best_local.to(torch.int64)
                )
                step = self.draft_model.map_draft_to_target(draft_id)
                draft_tokens.append(step)
                markov_embeds.append(markov_embed)
                prev = step
        else:
            # Draft-vocab logits for every slot; the Markov bias is added in
            # draft space and ids are remapped to target vocab after argmax.
            logits = self.draft_model.compute_draft_logits(valid_hidden)
            logits_3d = logits.view(padded_num_reqs, block_size, logits.shape[-1])
            for i in range(sample_start, block_size):
                markov_embed = self.draft_model.markov_embed(prev)
                bias = self.draft_model.markov_bias(markov_embed)
                step = self.draft_model.map_draft_to_target(
                    (logits_3d[:, i] + bias).argmax(dim=-1)
                )
                draft_tokens.append(step)
                markov_embeds.append(markov_embed)
                prev = step
        draft_tokens_chunk = torch.stack(draft_tokens, dim=1)

        if not self.use_confidence_head:
            return draft_tokens_chunk, hidden
        sampled_hidden = valid_hidden.view(padded_num_reqs, block_size, -1)[
            :, sample_start:
        ]
        confidence = self.draft_model.compute_confidence(
            sampled_hidden.flatten(0, 1),
            torch.stack(markov_embeds, dim=1).flatten(0, 1),
        )
        return draft_tokens_chunk, confidence.view(padded_num_reqs, -1)

    @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
    def _dspark_forward_and_sample_probabilistic(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        temperatures: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        gumbel_u: torch.Tensor,
        block_size: int,
        apply_topk_topp: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backbone forward + sequential probabilistic Markov sampling, in-graph.

        Draws exact categorical samples from ``q = softmax(mask(logits / T))``
        using synchronized exponential race noise (matching ``RejectionSampler``)
        and returns ``(draft_tokens_chunk, draft_probs_chunk, aux_out)`` so
        ``RejectionSampler`` runs exact Leviathan verification ``u * q < p``.
        """
        assert self.draft_model is not None
        hidden = self.draft_model.model(
            input_ids=input_ids,
            positions=positions,
        )

        padded_num_reqs = hidden.shape[0] // block_size
        valid_hidden = hidden[: padded_num_reqs * block_size]
        ids_3d = input_ids[: padded_num_reqs * block_size].view(
            padded_num_reqs, block_size
        )
        prev = ids_3d[:, 0]
        sample_start = 0 if self.sample_from_anchor else 1

        logits = self.draft_model.compute_draft_logits(valid_hidden)
        logits_3d = logits.view(padded_num_reqs, block_size, logits.shape[-1])

        is_greedy_row = temperatures.squeeze(-1) == 0
        inv_temp = 1.0 / (temperatures.to(torch.float32) + TEMPERATURE_EPS)
        f32_tiny = torch.finfo(torch.float32).tiny
        f32_max = 1.0 - torch.finfo(torch.float32).eps

        draft_tokens = []
        draft_probs = []
        markov_embeds = []
        for idx, i in enumerate(range(sample_start, block_size)):
            markov_embed = self.draft_model.markov_embed(prev)
            bias = self.draft_model.markov_bias(markov_embed)
            step_logits = logits_3d[:, i] + bias
            greedy_id = step_logits.argmax(dim=-1)

            scaled = step_logits.to(torch.float32) * inv_temp
            if apply_topk_topp:
                masked = apply_top_k_top_p(scaled, top_k, top_p, 0)
            else:
                masked = scaled
            probs = torch.softmax(masked, dim=-1)

            u_i = torch.clamp(gumbel_u[:, idx, :], min=f32_tiny, max=f32_max)
            exp_noise = -torch.log(u_i)
            sampled_id = torch.argmax(probs / (exp_noise + f32_tiny), dim=-1)
            draft_id = torch.where(is_greedy_row, greedy_id, sampled_id)

            step = self.draft_model.map_draft_to_target(draft_id)
            draft_tokens.append(step)
            draft_probs.append(probs)
            markov_embeds.append(markov_embed)
            prev = step

        draft_tokens_chunk = torch.stack(draft_tokens, dim=1)
        draft_probs_chunk = torch.stack(draft_probs, dim=1)

        if not self.use_confidence_head:
            return draft_tokens_chunk, draft_probs_chunk, hidden
        sampled_hidden = valid_hidden.view(padded_num_reqs, block_size, -1)[
            :, sample_start:
        ]
        confidence = self.draft_model.compute_confidence(
            sampled_hidden.flatten(0, 1),
            torch.stack(markov_embeds, dim=1).flatten(0, 1),
        )
        return draft_tokens_chunk, draft_probs_chunk, confidence.view(padded_num_reqs, -1)

    def _build_draft_sampling_params(
        self, start_index: int, num_reqs: int, padded_num_reqs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        runner = self.runner
        temps_cpu = torch.ones(padded_num_reqs, dtype=torch.float32)
        top_k_cpu = torch.zeros(padded_num_reqs, dtype=torch.int32)
        top_p_cpu = torch.ones(padded_num_reqs, dtype=torch.float32)

        end_index = start_index + num_reqs
        temps_cpu[:num_reqs].copy_(
            runner.input_batch.temperature_cpu_tensor[start_index:end_index].to(
                torch.float32
            )
        )
        active_top_k = runner.input_batch.top_k_cpu_tensor[start_index:end_index]
        top_k_cpu[:num_reqs].copy_(
            torch.where(
                active_top_k >= runner.vocab_size,
                torch.zeros_like(active_top_k),
                active_top_k,
            )
        )
        top_p_cpu[:num_reqs].copy_(
            runner.input_batch.top_p_cpu_tensor[start_index:end_index]
        )
        return (
            temps_cpu.unsqueeze(1).to(runner.device, non_blocking=True),
            top_k_cpu.unsqueeze(1).to(runner.device, non_blocking=True),
            top_p_cpu.unsqueeze(1).to(runner.device, non_blocking=True),
        )

    def _propose_chunk_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        block_size: int,
        chunk: DraftChunkInputs,
        chunk_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if chunk_index == 0:
            self._pending_draft_probs = None
        if not self.can_probabilistic_draft() or self.runner.input_batch.all_greedy:
            return self._dflash_forward_and_sample(input_ids, positions, block_size)

        runner = self.runner
        padded_num_reqs = input_ids.shape[0] // block_size
        k = self.speculative_config.num_speculative_tokens
        temperatures, top_k, top_p = self._build_draft_sampling_params(
            chunk.start_index, chunk.num_reqs, padded_num_reqs
        )
        sampling_generator = runner._get_sampling_generator()
        gumbel_u = torch.rand(
            (padded_num_reqs, k, runner.vocab_size),
            dtype=torch.float32,
            device=runner.device,
            generator=sampling_generator,
        )
        apply_topk_topp = (
            self._probabilistic_draft_topp and runner._sampler_applies_topk_topp()
        )
        draft_tokens_chunk, draft_probs_chunk, draft_aux = (
            self._dspark_forward_and_sample_probabilistic(
                input_ids,
                positions,
                temperatures,
                top_k,
                top_p,
                gumbel_u,
                block_size,
                apply_topk_topp,
            )
        )
        if self._pending_draft_probs is None:
            self._pending_draft_probs = []
        self._pending_draft_probs.append(
            (draft_probs_chunk, chunk.start_index, chunk.num_reqs)
        )
        return draft_tokens_chunk, draft_aux

    def _finish_propose(self, chunks: list[DraftChunkInputs]) -> None:
        del chunks
        pending, self._pending_draft_probs = self._pending_draft_probs, None
        if not pending or len(pending) != 1:
            # Multi-chunk proposals are rare (prefill mixes); fall back to
            # one-hot verify for the next step rather than dynamically slicing.
            self._draft_probs = None
            return
        probs, start_index, num_reqs = pending[0]
        bank_rows = self._prob_bank_rows()
        if probs.shape[0] > bank_rows:
            self._draft_probs = None
            return
        bank = (
            probs
            if probs.shape[0] == bank_rows
            else _pad_draft_probs_bank(probs, bank_rows)
        )
        req_ids = self.runner.input_batch.req_ids
        req_id_to_row = {req_ids[start_index + r]: r for r in range(num_reqs)}
        self._draft_probs = DraftProbs(
            bank=bank,
            req_id_to_row=req_id_to_row,
            num_spec_tokens=self.speculative_config.num_speculative_tokens,
        )

    @torch.no_grad()
    def precompile(self) -> None:
        super().precompile()
        if not self.can_probabilistic_draft() or getattr(
            self.runner, "_is_dspark_pd_producer", False
        ):
            return
        runner = self.runner
        block_size = self.block_size
        k = self.speculative_config.num_speculative_tokens
        bank_rows = self._prob_bank_rows()
        topp_variants = (False, True) if self._probabilistic_draft_topp else (False,)
        logger.info(
            "Precompiling DSpark probabilistic draft graphs (buckets=%s, topp=%s)...",
            self.draft_forward_buckets(),
            topp_variants,
        )
        with runner._precompile_timed("dspark probabilistic draft"):
            for num_tokens in self.draft_forward_buckets():
                actual_num_reqs = num_tokens // block_size
                input_ids = torch.zeros((num_tokens,), dtype=torch.int32).to(
                    runner.device
                )
                positions = torch.zeros((num_tokens,), dtype=torch.int32).to(
                    runner.device
                )
                num_tokens_per_req = num_tokens // actual_num_reqs
                query_start_loc = torch.cumsum(
                    torch.tensor([0] + [num_tokens_per_req] * actual_num_reqs, dtype=torch.int32),
                    dim=0,
                    dtype=torch.int32,
                ).to(runner.device)
                seq_lens = (
                    torch.ones((actual_num_reqs,), dtype=torch.int32).to(runner.device)
                    * num_tokens_per_req
                )
                request_distribution = torch.tensor(
                    [0, 0, actual_num_reqs], dtype=torch.int32
                ).to(runner.device)
                temperatures = torch.ones(
                    (actual_num_reqs, 1), dtype=torch.float32
                ).to(runner.device)
                top_k = torch.zeros((actual_num_reqs, 1), dtype=torch.int32).to(
                    runner.device
                )
                top_p = torch.ones((actual_num_reqs, 1), dtype=torch.float32).to(
                    runner.device
                )
                gumbel_u = torch.full(
                    (actual_num_reqs, k, runner.vocab_size),
                    0.5,
                    dtype=torch.float32,
                ).to(runner.device)
                model_len_flags = (
                    (True, False) if runner.most_model_len is not None else (True,)
                )
                for use_max_model_len in model_len_flags:
                    per_layer_attn_metadata = self._build_attn_metadata_for_draft(
                        num_reqs=actual_num_reqs,
                        start_index=0,
                        use_max_model_len=use_max_model_len,
                        seq_lens=seq_lens,
                        query_start_loc=query_start_loc,
                        request_distribution=request_distribution,
                        position_ids_override=positions,
                        padded_num_reqs=actual_num_reqs,
                    )
                    token_padding.mark_padding(0, num_tokens)
                    with (
                        set_forward_context(
                            per_layer_attn_metadata,
                            self.vllm_config,
                            num_tokens=num_tokens,
                            num_tokens_across_dp=runner._dp_num_tokens_across_dp(
                                num_tokens
                            ),
                        ),
                        set_vllm_model_wrapper_context(
                            mesh=runner.mesh, vllm_config=self.vllm_config
                        ),
                    ):
                        for apply_topk_topp in topp_variants:
                            toks, probs, _ = (
                                self._dspark_forward_and_sample_probabilistic(
                                    input_ids,
                                    positions,
                                    temperatures,
                                    top_k,
                                    top_p,
                                    gumbel_u,
                                    block_size,
                                    apply_topk_topp,
                                )
                            )
                            if actual_num_reqs < bank_rows:
                                probs = _pad_draft_probs_bank(probs, bank_rows)
                            synchronize_tensors([toks, probs], wait=True)
