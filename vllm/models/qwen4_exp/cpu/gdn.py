# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated DeltaNet layer for the Qwen4Exp CPU model.

Pure decode and uniform speculative-verify steps run the whole layer core
(conv update, gated delta rule and gated RMSNorm) as one C++ op; other steps
fall back to the shared CPU GDN path.
"""

import torch

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.cpu.gdn_attention import (
    cpu_gdn_attention_core,
)
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata


class Qwen4ExpCPUGatedDeltaNet(QwenGatedDeltaNetAttention):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert not self.gqa_interleaved_layout
        self._use_decode_op = (
            hasattr(torch.ops._C, "gdn_decode_cpu")
            and not is_conv_state_dim_first()
            and self.activation == "silu"
            and self.norm.activation in ("silu", "sigmoid")
        )

    def forward_cpu(self, hidden_states: torch.Tensor) -> torch.Tensor:
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)
        core_attn_out = torch.empty(
            (hidden_states.size(0), self.value_dim // self.tp_size),
            dtype=hidden_states.dtype,
        )
        torch.ops.vllm.qwen4_exp_cpu_gdn(mixed_qkvz, ba, core_attn_out, self.prefix)
        output, _ = self.out_proj(core_attn_out)
        return output

    def _decode_args(
        self, metadata: GDNAttentionMetadata, num_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None:
        """State indices, accepted-token counts and query offsets when the step
        is pure decode or uniform speculative verify; None otherwise."""
        if metadata.num_prefills or num_tokens != metadata.num_actual_tokens:
            return None
        state_len = self.kv_cache[0].size(1)
        width = self.conv1d.weight.size(-1)
        if metadata.spec_sequence_masks is None:
            if metadata.num_decodes != num_tokens or state_len != width - 1:
                return None
            assert metadata.non_spec_state_indices_tensor is not None
            assert metadata.non_spec_query_start_loc is not None
            return (
                metadata.non_spec_state_indices_tensor[:num_tokens],
                None,
                metadata.non_spec_query_start_loc[: num_tokens + 1],
            )
        rows = metadata.num_spec_decodes
        query_len = metadata.uniform_spec_sequence_length
        if (
            metadata.num_decodes
            or query_len is None
            or query_len != state_len - (width - 2)
            or rows * query_len != num_tokens
        ):
            return None
        assert metadata.spec_state_indices_tensor is not None
        assert metadata.num_accepted_tokens is not None
        assert metadata.spec_query_start_loc is not None
        return (
            metadata.spec_state_indices_tensor[:rows].to(torch.int32),
            metadata.num_accepted_tokens[:rows].to(torch.int32),
            metadata.spec_query_start_loc[: rows + 1].to(torch.int32),
        )

    def _core(
        self, mixed_qkvz: torch.Tensor, ba: torch.Tensor, output: torch.Tensor
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None:
            output.zero_()
            return
        assert isinstance(attn_metadata, dict)
        metadata = attn_metadata[self.prefix]
        assert isinstance(metadata, GDNAttentionMetadata)
        decode_args = (
            self._decode_args(metadata, mixed_qkvz.size(0))
            if self._use_decode_op
            else None
        )
        if decode_args is None:
            self._core_fallback(mixed_qkvz, ba, output)
            return
        state_indices, num_accepted_tokens, query_start_loc = decode_args
        torch.ops._C.gdn_decode_cpu(
            mixed_qkvz,
            ba,
            self.kv_cache[0],
            self.conv1d.weight,
            self.conv1d.bias,
            self.A_log,
            self.dt_bias,
            self.kv_cache[1],
            state_indices,
            num_accepted_tokens,
            query_start_loc,
            self.norm.weight,
            self.norm.eps,
            self.norm.activation == "sigmoid",
            self.num_k_heads // self.tp_size,
            self.head_k_dim,
            output,
        )

    def _core_fallback(
        self, mixed_qkvz: torch.Tensor, ba: torch.Tensor, output: torch.Tensor
    ) -> None:
        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        mixed_qkv, z = mixed_qkvz.split(
            [qkv_size, self.value_dim // self.tp_size], dim=-1
        )
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        b, a = ba.chunk(2, dim=-1)
        core_attn_out = torch.zeros_like(z)
        cpu_gdn_attention_core(mixed_qkv, b, a, core_attn_out, self.prefix)
        output.copy_(self.norm(core_attn_out, z).flatten(-2))


def qwen4_exp_cpu_gdn(
    mixed_qkvz: torch.Tensor,
    ba: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpCPUGatedDeltaNet):
        raise TypeError(f"{layer_name} is not a Qwen4Exp CPU GDN layer")
    layer._core(mixed_qkvz, ba, output)


direct_register_custom_op(
    op_name="qwen4_exp_cpu_gdn",
    op_func=qwen4_exp_cpu_gdn,
    mutates_args=["output"],
    dispatch_key="CPU",
)
