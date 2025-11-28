from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn.functional import scaled_dot_product_attention
from flash_dmattn.utils.mask import create_mask
from flash_dmattn.flash_dmattn_triton import triton_dmattn_func

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

import pdb
import sys
class ForkedPdb(pdb.Pdb):
    def interaction(self, *args, **kwargs):
        _stdin = sys.stdin
        try:
            sys.stdin = open('/dev/stdin')
            pdb.Pdb.interaction(self, *args, **kwargs)
        finally:
            sys.stdin = _stdin

class TritonDMAAttnBackend(AttentionBackend):
    def __init__(self, model_runner: ModelRunner):
        super().__init__()
        self.forward_metadata = None
        self.device = model_runner.device

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Init the metadata for a forward pass."""
        pass

    def _run_dma_forward_extend(
        self,
        query: torch.Tensor,
        output: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        scaling=None,
        enable_gqa=False,
        causal=True,
        A=None,
        dt_proj=None,
        layer_id=0,
        sliding_window_size=-1,
    ):
        """Run the extend forward by using torch native sdpa op.

        Args:
            query: [num_tokens, num_heads, head_size]
            output: [num_tokens, num_heads, head_size]
            k_cache: [max_total_num_tokens, num_heads, head_size]
            v_cache: [max_total_num_tokens, num_heads, head_size]
            req_to_token: [max_num_reqs, max_context_len]
            req_pool_indices: [num_seqs]
            seq_lens: [num_seqs]
            extend_prefix_lens: [num_seqs]
            extend_seq_lens: [num_seqs]
            scaling: float or None
            enable_gqa: bool
            causal: bool

        Returns:
            output: [num_tokens, num_heads, head_size]
        """

        assert seq_lens.shape[0] == extend_prefix_lens.shape[0]
        assert seq_lens.shape[0] == extend_seq_lens.shape[0]

        # ForkedPdb().set_trace()
        # print(f"_run_dma_forward_extend {query.shape=} {output.shape=} {k_cache.shape=} {v_cache.shape=}")
        # print(f"_run_dma_forward_extend {req_to_token=} {req_pool_indices=} {seq_lens=} {extend_prefix_lens=} {extend_seq_lens=} {seq_lens.shape[0]=}")

        # [num_tokens, num_heads, head_size] -> [num_heads, num_tokens, head_size]
        query = query.movedim(0, query.dim() - 2)

        start_q, start_kv = 0, 0
        for seq_idx in range(seq_lens.shape[0]):
            # print(f"_run_dma_forward_extend {seq_idx=}")
            # TODO: this loop process a sequence per iter, this is inefficient.
            # Need optimize the performance later.

            extend_seq_len_q = extend_seq_lens[seq_idx]
            prefill_seq_len_q = extend_prefix_lens[seq_idx]

            seq_len_kv = seq_lens[seq_idx]
            end_q = start_q + extend_seq_len_q
            end_kv = start_kv + seq_len_kv

            per_req_query = query[:, start_q:end_q, :]
            per_req_query_redudant = torch.empty(
                (per_req_query.shape[0], seq_len_kv, per_req_query.shape[2]),
                dtype=per_req_query.dtype,
                device=per_req_query.device,
            )

            per_req_query_redudant[:, prefill_seq_len_q:, :] = per_req_query

            # get key and value from cache. per_req_tokens contains the kv cache
            # index for each token in the sequence.
            req_pool_idx = req_pool_indices[seq_idx]
            per_req_tokens = req_to_token[req_pool_idx, :seq_len_kv]
            per_req_key = k_cache[per_req_tokens].movedim(0, query.dim() - 2)
            per_req_value = v_cache[per_req_tokens].movedim(0, query.dim() - 2)

            dt_states = dt_proj(per_req_value.transpose(0, 1).reshape(1, per_req_value.shape[1], -1))
            attn_bias = (A * torch.nn.functional.softplus(dt_states)).transpose(-1, -2).unsqueeze(-2)
            attn_mask = None
            keep_window_size = sliding_window_size
            if attn_bias.shape[-1] > keep_window_size:
                attn_mask = create_mask(
                    attn_bias,
                    attn_mask,
                    batch_size=1,
                    query_len=per_req_query_redudant.shape[1],
                    key_len=per_req_key.shape[1],
                    window_size=keep_window_size,
                    min_dtype=torch.finfo(per_req_query_redudant.dtype).min,
                    # block_size=64,
                    type="topk")

            attn_output = triton_dmattn_func(
                per_req_query_redudant.unsqueeze(0).transpose(1, 2),
                per_req_key.unsqueeze(0).transpose(1, 2),
                per_req_value.unsqueeze(0).transpose(1, 2),
                attn_mask=attn_mask,
                attn_bias=attn_bias,
                is_causal=True,
                softmax_scale=scaling,
            )
            per_req_out_redudant = attn_output.squeeze(0)
            output[start_q:end_q, :, :] = per_req_out_redudant[prefill_seq_len_q:, :, :]
            # print(f"_run_dma_forward_extend {layer_id=} {attn_bias.shape=} {dt_states.shape=} {attn_output.shape=}")
            # print(f"_run_dma_forward_extend {layer_id=} {attn_bias=} {dt_states=} {attn_output=}")
            # print(f"_run_dma_forward_extend {per_req_query_redudant.shape=} {per_req_key.shape=} {per_req_value.shape=} {per_req_out_redudant.shape=} {output.shape=}")
            start_q, start_kv = end_q, end_kv
        return output

    def _run_dma_forward_decode(
        self,
        query: torch.Tensor,
        output: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        scaling=None,
        enable_gqa=False,
        causal=True,
        A=None,
        dt_proj=None,
        sliding_window_size=-1,
    ):
        """Run the decode forward by using torch native sdpa op.

        Args:
            query: [num_tokens, num_heads, head_size]
            output: [num_tokens, num_heads, head_size]
            k_cache: [max_total_num_tokens, num_heads, head_size]
            v_cache: [max_total_num_tokens, num_heads, head_size]
            req_to_token: [max_num_reqs, max_context_len]
            req_pool_indices: [num_seqs]
            seq_lens: [num_seqs]
            scaling: float or None
            enable_gqa: bool
            causal: bool

        Returns:
            output: [num_tokens, num_heads, head_size]
        """
        # print(f"_run_dma_forward_decode {query.shape=} {output.shape=} {k_cache.shape=} {v_cache.shape=}")
        # print(f"_run_dma_forward_decode {req_to_token=} {req_pool_indices=} {seq_lens=} {seq_lens.shape[0]=}")
        #print(f"_run_dma_forward_decode {A=} {dt_proj.weight=}")

        # [num_tokens, num_heads, head_size] -> [num_heads, num_tokens, head_size]
        query = query.movedim(0, query.dim() - 2)

        start_q, start_kv = 0, 0
        for seq_idx in range(seq_lens.shape[0]):
            # print(f"_run_dma_forward_decode {seq_idx=}")
            # TODO: this loop process a sequence per iter, this is inefficient.
            # Need optimize the performance later.

            seq_len_q = 1
            seq_len_kv = seq_lens[seq_idx]
            end_q = start_q + seq_len_q
            end_kv = start_kv + seq_len_kv

            per_req_query = query[:, start_q:end_q, :]

            # get key and value from cache. per_req_tokens contains the kv cache
            # index for each token in the sequence.
            req_pool_idx = req_pool_indices[seq_idx]
            per_req_tokens = req_to_token[req_pool_idx, :seq_len_kv]
            per_req_key = k_cache[per_req_tokens].movedim(0, query.dim() - 2)
            per_req_value = v_cache[per_req_tokens].movedim(0, query.dim() - 2)

            dt_states = dt_proj(per_req_value.transpose(0, 1).reshape(1, per_req_value.shape[1], -1))
            attn_bias = (A * torch.nn.functional.softplus(dt_states)).transpose(-1, -2).unsqueeze(-2)
            attn_mask = None
            keep_window_size = 2048
            if attn_bias.shape[-1] > keep_window_size:
                attn_mask = create_mask(
                    attn_bias,
                    attn_mask,
                    batch_size=1,
                    query_len=per_req_query.shape[1],
                    key_len=per_req_key.shape[1],
                    window_size=keep_window_size,
                    min_dtype=torch.finfo(per_req_query.dtype).min,
                    # block_size=64,
                    type="topk")

            # print(f"_run_dma_forward_decode {attn_bias.shape=} {dt_states.shape=} {attn_mask=}")
            attn_output = triton_dmattn_func(
                per_req_query.unsqueeze(0).transpose(1, 2),
                per_req_key.unsqueeze(0).transpose(1, 2),
                per_req_value.unsqueeze(0).transpose(1, 2),
                attn_mask=attn_mask,
                attn_bias=attn_bias,
                is_causal=True,
                softmax_scale=scaling,
            )
            per_req_out = attn_output.squeeze(0)
            output[start_q:end_q, :, :] = per_req_out
            # print(f"_run_dma_forward_decode {per_req_query.shape=} {per_req_key.shape=} {per_req_value.shape=} {per_req_out.shape=} {output.shape=}")
            start_q, start_kv = end_q, end_kv

        return output

    def forward_extend(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        A=None,
        dt_proj=None,
        sliding_window_size=-1,
    ):
        # print(f"forward_extend {A.shape=} {dt_proj.weight.shape=} {q.shape=} {k.shape=} {v.shape=}")

        if layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q)

        if layer.is_cross_attention:
            cache_loc = forward_batch.encoder_out_cache_loc
        else:
            cache_loc = forward_batch.out_cache_loc

        if save_kv_cache:
            forward_batch.token_to_kv_pool.set_kv_buffer(layer, cache_loc, k, v)

        use_gqa = layer.tp_q_head_num != layer.tp_k_head_num

        q_ = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        o_ = o.view(-1, layer.tp_q_head_num, layer.v_head_dim)

        causal = True
        if layer.is_cross_attention or layer.attn_type == AttentionType.ENCODER_ONLY:
            causal = False

        self._run_dma_forward_extend(
            q_,
            o_,
            forward_batch.token_to_kv_pool.get_key_buffer(layer.layer_id),
            forward_batch.token_to_kv_pool.get_value_buffer(layer.layer_id),
            forward_batch.req_to_token_pool.req_to_token,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            forward_batch.extend_prefix_lens,
            forward_batch.extend_seq_lens,
            scaling=layer.scaling,
            enable_gqa=use_gqa,
            causal=causal,
            A=A,
            dt_proj=dt_proj,
            layer_id=layer.layer_id,
            sliding_window_size=sliding_window_size,
        )
        return o

    def forward_decode(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        A=None,
        dt_proj=None,
        sliding_window_size=-1,
    ):
        # During torch.compile, there is a bug in rotary_emb that causes the
        # output value to have a 3D tensor shape. This reshapes the output correctly.
        q = q.reshape(-1, layer.tp_q_head_num * layer.qk_head_dim)
        # print(f"forward_decode {A.shape=} {dt_proj.weight.shape=} {q.shape=} {k.shape=} {v.shape=}")

        if layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q)

        if layer.is_cross_attention:
            cache_loc = forward_batch.encoder_out_cache_loc
        else:
            cache_loc = forward_batch.out_cache_loc

        if save_kv_cache:
            forward_batch.token_to_kv_pool.set_kv_buffer(layer, cache_loc, k, v)

        use_gqa = layer.tp_q_head_num != layer.tp_k_head_num

        q_ = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        o_ = o.view(-1, layer.tp_q_head_num, layer.v_head_dim)

        self._run_dma_forward_decode(
            q_,
            o_,
            forward_batch.token_to_kv_pool.get_key_buffer(layer.layer_id),
            forward_batch.token_to_kv_pool.get_value_buffer(layer.layer_id),
            forward_batch.req_to_token_pool.req_to_token,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            scaling=layer.scaling,
            enable_gqa=use_gqa,
            causal=True,
            A=A,
            dt_proj=dt_proj,
            sliding_window_size=sliding_window_size,
        )

        return o

    def support_triton(self):
        return True
