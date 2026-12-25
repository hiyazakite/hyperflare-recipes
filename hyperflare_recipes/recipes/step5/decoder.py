# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Step-5 layers with FP32 residuals, expert overlap, and vocabulary sharding."""

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.collectives import (
    PreparedAllReduce,
    PreparedAllReduceAdd,
    PreparedAllReduceRMSNorm,
)
from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.expert_overlap import (
    SHARED_EXPERT_SCHEDULE_SERIAL,
    ConcurrentSharedExpert,
    SharedExpertScheduleTrial,
    bind_shared_expert_schedule,
    build_moe_schedule_trial,
    child_plans_digest,
    collect_shared_expert_schedule_plans,
    default_shared_expert_schedule,
    make_shared_expert_schedule_key,
    register_shared_expert_schedule_target,
    schedule_launch_order,
    session_autotune_enabled,
    weight_format_signature,
)
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import PreparedRoutedExperts, PreparedRouter, RouterScratch
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.tuning import register_finalizer

from .attention import AttentionScratch, PreparedAttention


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    local_embedding: torch.Tensor
    normalized: torch.Tensor
    residual: torch.Tensor
    attention: AttentionScratch
    dense: MLPScratch
    shared: MLPScratch
    router_logits: torch.Tensor
    router: RouterScratch
    experts: torch.Tensor
    partial: torch.Tensor
    reduced: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config, shard, tokens, samples, context, device, *, buffers=None):
        from ignition.preparation.scratch import GraphBufferPool

        c = config.text
        if buffers is None:
            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()
        def zeros(rows, columns, dtype=torch.bfloat16, *, cursor=buffers):
            return cursor.zeros((rows, columns), dtype)
        width = config.vocabulary_partition(shard)[2]
        embedding, local_embedding = zeros(tokens, config.hidden), zeros(tokens, config.hidden // shard.world_size)
        normalized, residual = zeros(tokens, config.hidden), zeros(tokens, config.hidden, torch.float32)
        reduced = zeros(tokens, config.hidden, torch.float32)
        attn, dense_stage, routed_stage = (buffers.fork() for _ in range(3))
        attention = AttentionScratch.allocate(config, shard, tokens, context, device, requests=samples, buffers=attn)
        dense = MLPScratch.allocate(tokens, config.hidden, c["intermediate_size"] // shard.world_size, device, buffers=dense_stage)
        shared = MLPScratch.allocate(tokens, config.hidden, c["share_expert_dim"] // shard.world_size, device, buffers=routed_stage)
        router_logits = zeros(tokens, c["moe_num_experts"], torch.float32, cursor=routed_stage)
        router = RouterScratch.allocate(tokens, device, experts=c["moe_num_experts"], top_k=c["moe_top_k"], buffers=routed_stage)
        experts = zeros(tokens, config.hidden, cursor=routed_stage)
        partial = zeros(tokens, config.hidden, torch.float32, cursor=routed_stage)
        buffers.join(attn, dense_stage, routed_stage)
        return cls(embedding, local_embedding, normalized, residual, attention, dense, shared,
            router_logits, router, experts, partial, reduced, zeros(samples, config.hidden),
            zeros(samples, width), zeros(samples, config.vocabulary))

    def rows(self, tokens, samples):
        return type(self)(*(getattr(self, field).rows(tokens) if field in ("attention", "dense", "shared", "router")
            else getattr(self, field)[:samples if field in ("hidden", "local_logits", "logits") else tokens]
            for field in self.__dataclass_fields__))


class PreparedFeedForward(torch.nn.Module):
    def __init__(self, layer, weights, config, scratch, *, runtime, coordinator, session, name, workspace, overlap,
                 reduce_output=True, activation_mode="auto", num_valid_tokens=None,
                 prefill: bool = False, tune_overlap: bool = True):
        super().__init__()
        self.scratch = scratch
        source = scratch.normalized
        self._tokens = int(source.shape[0])
        self._hidden = int(source.shape[1])
        self._device = source.device
        self._prefill = bool(prefill)
        self._activation_mode = str(activation_mode)
        self._bound_num_valid_tokens = num_valid_tokens
        self._has_num_valid_tokens = num_valid_tokens is not None
        self._overlap_owner = None
        self._overlap_finalized = False
        self.concurrent_shared = None
        self.shared_expert_schedule = SHARED_EXPERT_SCHEDULE_SERIAL
        self._schedule_handle = None

        c = config.text
        routed = weights.experts is not None
        mlp_scratch = scratch.shared if routed else scratch.dense
        swiglu_limit = c["swiglu_limits_shared" if routed else "swiglu_limits"][layer]
        self.mlp = PreparedMLP(source, weights.mlp, mlp_scratch.gate_up, mlp_scratch.intermediate, mlp_scratch.output,
            session=session, name=name + ".shared" if routed else name + ".dense", workspace=workspace,
            swiglu_limit=swiglu_limit, round_silu=False, clamp_after_silu=True, activation_mode=activation_mode)
        self.experts = None
        if routed:
            self.router_projection = UnquantizedProjection(source, weights.router, scratch.router_logits,
                                                           session=session, name=name + ".router")
            self.router = PreparedRouter(scratch.router_logits, scratch.router, session=session, name=name + ".route",
                score_func="sigmoid", renormalize=True, routed_scaling_factor=c["moe_router_scaling_factor"],
                correction_bias=weights.correction, num_valid_tokens=num_valid_tokens)
            self.experts = PreparedRoutedExperts(source, weights.experts, scratch.router.ids, scratch.router.weights,
                scratch.experts, session=session, name=name + ".experts", workspace=workspace,
                router_plan=self.router.plan)
            if overlap and self._tokens <= 256:
                self._overlap_owner = ConcurrentSharedExpert(self.mlp, parallel_plans=(self.router_projection.plan,
                    self.router.plan, self.experts.plan), session=session, workspace=workspace)
                bind_shared_expert_schedule(self, default_shared_expert_schedule(overlap=True, defer_launch=False),
                    release_unused_owner=False)
                sh_intermediate = int(mlp_scratch.intermediate.shape[-1])

                def finalize_overlap():
                    if self._overlap_finalized:
                        return
                    self._overlap_finalized = True
                    # The routed expert finalizer binds the selected kernel before this callback.
                    binding = getattr(self.experts, "binding", None)
                    default_defer = self._tokens <= 2 and binding is not None and binding.implementation == "micro"
                    default_schedule = default_shared_expert_schedule(overlap=True, defer_launch=default_defer)
                    is_offloaded = (
                        getattr(weights.experts, "_is_offloaded_layer_scales", False)
                        or getattr(self.experts, "_is_offloaded_layer_scales", False)
                        or getattr(self.experts, "_is_tiered_routed_experts", False)
                    )
                    register_schedule = bool(tune_overlap and session_autotune_enabled(session) and not is_offloaded)
                    bind_shared_expert_schedule(self, default_schedule, release_unused_owner=not register_schedule)
                    if not register_schedule or self._schedule_handle is not None:
                        return
                    schedule_key = make_shared_expert_schedule_key(
                        hidden=self._hidden, sh_intermediate=sh_intermediate, rows=self._tokens, device=self._device,
                        routed_signature={
                            "recipe": "step5",
                            "cls": "PreparedFeedForward",
                            "prefill": self._prefill,
                            "num_experts": int(c["moe_num_experts"]),
                            "top_k": int(c["moe_top_k"]),
                            "routed_intermediate": int(weights.experts.intermediate_size),
                            "default_defer": bool(default_defer),
                            "has_num_valid_tokens": self._has_num_valid_tokens,
                            "activation_mode": self._activation_mode,
                            "routed_scaling_factor": float(c["moe_router_scaling_factor"]),
                            "swiglu_limit_shared": None if swiglu_limit is None else float(swiglu_limit),
                            "experts_format": weight_format_signature(weights.experts),
                            "shared_gate_up_format": weight_format_signature(getattr(weights.mlp, "gate_up", None)),
                            "shared_down_format": weight_format_signature(getattr(weights.mlp, "down", None)),
                            "router_dtype": str(weights.router.dtype),
                            "correction_dtype": None if weights.correction is None else str(weights.correction.dtype),
                        },
                    )
                    self._schedule_handle = register_shared_expert_schedule_target(
                        session, key=schedule_key, default_schedule=default_schedule,
                        make_trial=self._build_schedule_trial, apply_schedule=self.apply_shared_expert_schedule,
                        plan_signature=self._schedule_plan_digest,
                    )

                register_finalizer(session, finalize_overlap, workspace=workspace)
        self.reduction = PreparedAllReduce(scratch.partial, scratch.reduced, runtime=runtime, coordinator=coordinator,
                                           session=session, name=name + ".reduce") if reduce_output else None

    @property
    def concurrent(self):
        return self.concurrent_shared

    def apply_shared_expert_schedule(self, schedule: str) -> None:
        bind_shared_expert_schedule(self, schedule)

    def _schedule_plans(self):
        return collect_shared_expert_schedule_plans(
            router_projection=self.router_projection, router_role="router", router=self.router,
            experts=self.experts, shared=self.mlp,
        )

    def _schedule_plan_digest(self) -> str:
        return child_plans_digest(self._schedule_plans())

    def _build_schedule_trial(self) -> SharedExpertScheduleTrial:
        return build_moe_schedule_trial(
            self, tokens=self._tokens, hidden=self._hidden, device=self._device, plans=self._schedule_plans(),
            has_num_valid_tokens=self._has_num_valid_tokens, live_arg_name="num_valid_tokens",
            signature_kind="prefill" if self._prefill else "decode",
        )

    def _run_routed_and_shared(self, normalized, *, overlap, launch_order):
        if overlap is not None:
            overlap.start(normalized, launch_order=launch_order)
        self.router(self.router_projection(normalized))
        routed = self.experts()
        shared = (self.mlp(normalized) if overlap is None
                  else overlap.finish(normalized, routed, launch_order=launch_order))
        return routed, shared

    def _run_schedule(self, source, *, schedule: str, num_valid_tokens: torch.Tensor | None = None):
        if self.experts is None:
            raise ValueError("PreparedFeedForward._run_schedule requires routed experts")
        if self._has_num_valid_tokens and num_valid_tokens is None:
            raise ValueError("PreparedFeedForward._run_schedule requires num_valid_tokens")
        launch_order = schedule_launch_order(schedule)
        overlap = None if launch_order is None else self._overlap_owner
        if launch_order is not None and overlap is None:
            raise ValueError(f"cannot run overlapped shared-expert schedule {schedule!r} without an active overlap owner")
        s = self.scratch
        s.normalized.copy_(source)
        if self._bound_num_valid_tokens is not None and num_valid_tokens is not None:
            self._bound_num_valid_tokens.copy_(num_valid_tokens)
        return self._run_routed_and_shared(s.normalized, overlap=overlap, launch_order=launch_order)

    def forward(self, hidden):
        s = self.scratch
        s.normalized.copy_(hidden)
        if self.experts is None:
            projected = self.mlp(s.normalized)
            if self.reduction is None:
                return projected
            s.partial.copy_(projected)
        else:
            routed, shared = self._run_routed_and_shared(s.normalized, overlap=self.concurrent_shared, launch_order=None)
            s.partial.copy_(shared.float() + routed.float())
        if self.reduction is None:
            return s.partial
        reduced = self.reduction(s.partial)
        return reduced.bfloat16() if self.experts is None else reduced


class PreparedDecoderLayer(torch.nn.Module):
    def __init__(self, weights, attention, feed_forward, scratch, epsilon, *, session, name, accumulate=False,
                 runtime=None, coordinator=None, input_normalized=False, next_norm=None, final_add=False):
        super().__init__()
        self.attention, self.feed_forward = attention, feed_forward
        self.input_norm = None if input_normalized else PreparedRMSNorm(scratch.residual, weights.input_norm, scratch.normalized,
            eps=epsilon, session=session, name=name + ".input_norm", zero_centered=True,
            residual=scratch.reduced if accumulate else None)
        self.fused_attention = attention.reduction is None
        if self.fused_attention:
            self.post_attention_norm = PreparedAllReduceRMSNorm(scratch.attention.projected_output, scratch.residual,
                weights.post_attention_norm, scratch.normalized, eps=epsilon, runtime=runtime, coordinator=coordinator,
                session=session, name=name + ".attention_reduce_norm", zero_centered=True, reduction_dtype=torch.bfloat16)
        else:
            self.post_attention_norm = PreparedRMSNorm(scratch.residual, weights.post_attention_norm, scratch.normalized,
                eps=epsilon, session=session, name=name + ".post_attention_norm", zero_centered=True,
                residual=scratch.attention.projected_output)
        mlp_output = scratch.dense.output if weights.experts is None else scratch.partial
        self.output_norm = None if next_norm is None else PreparedAllReduceRMSNorm(mlp_output, scratch.residual,
            next_norm, scratch.normalized, eps=epsilon, runtime=runtime, coordinator=coordinator, session=session,
            name=name + ".mlp_reduce_norm", zero_centered=True,
            reduction_dtype=torch.bfloat16 if weights.experts is None else None)
        self.output_add = None if (next_norm is not None or not final_add) else PreparedAllReduceAdd(mlp_output,
            scratch.residual, runtime=runtime, coordinator=coordinator, session=session,
            name=name + ".mlp_reduce_add",
            reduction_dtype=torch.bfloat16 if weights.experts is None else None)

    def forward(self, residual, update=None):
        hidden = update if self.input_norm is None else self.input_norm(residual, update)
        attended = self.attention(hidden)
        normalized = (self.post_attention_norm(attended, residual) if self.fused_attention
                      else self.post_attention_norm(residual, attended))
        update = self.feed_forward(normalized)
        if self.output_norm is not None:
            return self.output_norm(update, residual)
        if self.output_add is not None:
            self.output_add(update, residual)
            return None
        return update


class PreparedDecoder:
    def __init__(self, weights, scratch, metadata, pool, *, mode, runtime, embedding_runtime, vocabulary_runtime,
                 coordinator, session, name, workspace, overlap=True, vision=None, buffers=None, scoring=None,
                 tune_overlap: bool = True):
        self.weights, self.scratch, self.metadata, self.pool = weights, scratch, metadata, pool
        self.vision = vision if mode == "prefill" else None
        self.auxiliary = ((torch.zeros_like(scratch.embedding) if buffers is None
                           else buffers.zeros(scratch.embedding.shape, scratch.embedding.dtype))
                          if weights.draft is not None else None)
        self.embedding = PreparedShardedEmbedding(weights.embedding, metadata.token_ids, scratch.local_embedding,
            scratch.embedding, runtime=embedding_runtime, coordinator=coordinator, session=session,
            name=name + ".embedding", num_rows=metadata.live_counts[:1])
        self.layers = []
        fused = PreparedAllReduceRMSNorm.fits(runtime, scratch.partial)
        for index, w in enumerate(weights.layers):
            prefix = f"{name}.layer{index}"
            common = {"runtime": runtime, "coordinator": coordinator, "session": session, "workspace": workspace}
            attention = PreparedAttention(index, w, weights.config, weights.shard, scratch.normalized,
                scratch.attention, metadata, pool, mode=mode, name=prefix + ".attention", reduce_output=not fused, buffers=buffers, **common)
            next_norm = weights.layers[index + 1].input_norm if fused and index + 1 < len(weights.layers) else None
            final_add = fused and next_norm is None
            feed_forward = PreparedFeedForward(index, w, weights.config, scratch, name=prefix + ".mlp",
                                               overlap=overlap, reduce_output=not (next_norm is not None or final_add),
                                               num_valid_tokens=metadata.live_counts[:1], prefill=mode == "prefill",
                                               tune_overlap=tune_overlap, **common)
            self.layers.append(PreparedDecoderLayer(w, attention, feed_forward, scratch,
                weights.config.text["rms_norm_eps"], session=session, name=prefix, accumulate=index > 0,
                runtime=runtime, coordinator=coordinator, input_normalized=fused and index > 0, next_norm=next_norm,
                final_add=final_add))
        self.sampled_hidden = (torch.empty_like(scratch.hidden) if buffers is None
                               else buffers.zeros(scratch.hidden.shape, scratch.hidden.dtype))
        self.norm = PreparedRMSNorm(self.sampled_hidden, weights.norm, scratch.hidden,
            eps=weights.config.text["rms_norm_eps"], session=session, name=name + ".norm", zero_centered=True)
        self.scoring = None if scoring is None else scoring.prepare(scratch.embedding, weights.head,
            vocabulary=weights.config.text["vocab_size"], session=session, coordinator=coordinator,
            name=name + ".prompt", copy_source=True)
        self.score_norm = None if self.scoring is None else PreparedRMSNorm(self.scoring.source, weights.norm,
            self.scoring.source, eps=weights.config.text["rms_norm_eps"], session=session,
            name=name + ".prompt_norm", zero_centered=True)
        self.head = PreparedVocabularyProjection(scratch.hidden, weights.head, scratch.local_logits, scratch.logits,
            runtime=vocabulary_runtime, coordinator=coordinator, session=session, name=name + ".head", buffers=buffers)

    def __call__(self):
        local = self.embedding.lookup()
        if self.vision is not None:
            self.vision.inject(self.metadata, local)
        residual = self.scratch.residual
        residual.copy_(self.embedding.gather(local))
        update = None
        for layer in self.layers:
            update = layer(residual, update)
            if layer.output_norm is None and layer.output_add is None:
                # Dense blocks narrow their reduced output before residual addition.
                update = update.float()
        if update is not None:
            residual.add_(update)
        if self.auxiliary is not None:
            self.auxiliary.copy_(residual)
        # The checkpoint narrows the residual before its final normalization.
        self.sampled_hidden.copy_(residual[self.metadata.sample_indices])
        self.norm(self.sampled_hidden)
        if self.scoring is not None:
            self.scoring.source.copy_(residual)
            self.score_norm(self.scoring.source)
            self.scoring()
        self.head(self.scratch.hidden)

    def commit(self, counts):
        for layer in self.layers:
            layer.attention.commit(counts)

    def scratch_tensors(self):
        return (self.auxiliary, self.sampled_hidden, self.head.gathered,
                *(layer.attention.scratch_tensors() for layer in self.layers))
