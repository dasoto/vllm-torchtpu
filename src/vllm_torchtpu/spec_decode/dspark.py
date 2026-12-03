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

PoC scope: greedy draft sampling only (argmax + d2t remap); probabilistic
Gumbel-coupled sampling is not implemented. Adaptive verification scores the
drafts with the checkpoint's confidence head (``adaptive_verification.py``).
"""

from __future__ import annotations

import os
from typing import NamedTuple

import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_tp_group

from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs

logger = init_logger(__name__)


class DraftConfidences(NamedTuple):
    """One proposal's per-chunk ``[rows, K]`` acceptance confidences at the
    chunk's bucketed rows, and each chunk's ``(start_index, num_reqs)`` span
    of the input batch."""

    chunks: list[torch.Tensor]
    spans: list[tuple[int, int]]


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
