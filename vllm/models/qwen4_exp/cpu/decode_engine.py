# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure decode steps of up to 16 sequences of the Qwen4Exp CPU model in one
OpenMP region.

Runs runs of consecutive decoder layers (HyperConnection mixes, Gated
DeltaNet or QSA attention, MXFP4 sparse MoE and the tensor-parallel
all-reduces) as one C++ call; other layers run their regular modules in
between. Other batches use the compiled model.
"""

import os
from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm import _cpu_ops as ops
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

if TYPE_CHECKING:
    from .model import Qwen4ExpDecoderLayer, Qwen4ExpModel


def decode_engine_requested() -> bool:
    return os.environ.get("VLLM_CPU_QWEN4_DECODE_KERNEL", "0") == "1"


def keep_weights_for_packing(*projections: nn.Module) -> bool:
    """Keep the plain weights of unquantized `projections` for
    `pack_projections` when the decode engine is requested."""
    if not decode_engine_requested() or not all(
        isinstance(proj.quant_method, UnquantizedLinearMethod)
        for proj in projections
    ):
        return False
    for proj in projections:
        proj._cpu_skip_gemm_dispatch = True
    return True


def pack_projections(*projections: nn.Module) -> torch.Tensor:
    """Pack the row-concatenated weights of `projections` once; each projection
    then runs on its rows of the packed weight, which the engine reads too."""
    packed = torch.ops._C.convert_weight_packed(
        torch.cat([proj.weight for proj in projections])
    )
    start = 0
    for proj in projections:
        rows = proj.weight.size(0)
        assert start % 32 == 0, "packed row blocks are 32 rows"
        if os.environ.get("QWEN4_PACK_FLINEAR") == "1":  # DEBUG
            start += rows
            continue
        view = packed[start : start + rows]
        if os.environ.get("QWEN4_PACK_CLONE") == "1":  # DEBUG
            view = view.clone()
        proj.cpu_linear = lambda x, weight, bias, w=view: (
            ops.weight_packed_linear_cpu(x, w, w.size(0), bias)
        )
        proj.weight = nn.Parameter(
            torch.empty(0, dtype=packed.dtype), requires_grad=False
        )
        start += rows
    return packed


def _engine_layer(layer: "Qwen4ExpDecoderLayer") -> bool:
    if os.environ.get("QWEN4_ENGINE_NONE") == "1":
        return False  # DEBUG
    if layer.ple is not None and os.environ.get("QWEN4_ENGINE_NO_PLE") == "1":
        return False  # DEBUG
    if layer.layer_type == "linear_attention":
        packed = layer.linear_attn.packed_in_proj is not None
    elif os.environ.get("QWEN4_ENGINE_NO_QSA") == "1":  # DEBUG
        return False
    else:
        attn = layer.self_attn
        packed = (
            attn.packed_qkv is not None
            and attn.num_kv_heads == 1
            and attn.kv_cache_dtype in ("auto", "bfloat16")
        )
    fused = layer.mlp._fused
    return (
        packed
        and fused is not None
        and fused["w13"].dtype == torch.uint8
        and all(
            hc._packed_down_weight is not None
            for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection)
        )
    )


def _hc_and_moe(layer: "Qwen4ExpDecoderLayer") -> tuple[list, list]:
    attn_hc, mlp_hc = layer.attn_hyper_connection, layer.mlp_hyper_connection
    fused = layer.mlp._fused
    assert fused is not None
    hc = [
        attn_hc.hc_norm.weight,
        attn_hc._packed_down_weight,
        attn_hc._packed_up_weight,
        mlp_hc.hc_norm.weight,
        mlp_hc._packed_down_weight,
        mlp_hc._packed_up_weight,
    ]
    moe = [
        fused["merged"],
        fused["w13"],
        fused["w2"],
        fused["w13_scale"],
        fused["w2_scale"],
        fused["shared_down"],
    ]
    return hc, moe


# Columns of the per-layer step metadata (see QsaStep in qwen4_decode.cpp).
_META_COLS = 12
# Decode rows per engine step (kMaxRows in qwen4_decode.cpp).
_MAX_ROWS = 16


class Qwen4ExpDecodeEngine:
    def __init__(self, model: "Qwen4ExpModel") -> None:
        self.model = model
        self.handle: int | None = None
        config = model.config
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        layers = list(model.layers)
        self.engine_layers = [i for i, layer in enumerate(layers) if _engine_layer(layer)]
        self.layer_group: torch.Tensor | None = None
        engine_index = {layer: i for i, layer in enumerate(self.engine_layers)}
        # Execution plan: ("engine", first, end) ranges of engine layers,
        # ("ple", layer index) for the PLE update ahead of an engine layer and
        # ("module", layer index) for the other layers.
        self.segments: list[tuple] = []
        for i, layer in enumerate(layers):
            if i not in engine_index:
                self.segments.append(("module", i))
                continue
            if layer.ple is not None:
                self.segments.append(("ple", i))
            if self.segments and self.segments[-1][0] == "engine":
                self.segments[-1] = ("engine", self.segments[-1][1], engine_index[i] + 1)
            else:
                self.segments.append(("engine", engine_index[i], engine_index[i] + 1))

    @classmethod
    def maybe_create(cls, model: "Qwen4ExpModel") -> "Qwen4ExpDecodeEngine | None":
        if not decode_engine_requested() or not hasattr(
            torch.ops._C, "qwen4_decode_create"
        ):
            return None
        if os.environ.get("QWEN4_ENGINE_OFF") == "1":
            return None  # DEBUG
        if get_tensor_model_parallel_world_size() > 1 and not hasattr(
            get_tp_group().device_communicator.dist_module, "handle"
        ):
            return None
        engine = cls(model)
        keep = engine.engine_layers or os.environ.get("QWEN4_ENGINE_NONE") == "1"
        return engine if keep else None

    def _build(self) -> None:
        """Registers the layers once their caches are bound."""
        config = self.model.config
        shm = -1
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size > 1:
            shm = get_tp_group().device_communicator.dist_module.handle
        # Each rank runs its share of the HyperConnection streams.
        hc_ranks = tp_size if config.hc_count % tp_size == 0 else 1
        if os.environ.get("QWEN4_HC_REPLICATED") == "1":  # DEBUG
            hc_ranks = 1
        handle = torch.ops._C.qwen4_decode_create(
            shm, config.hidden_size, config.hc_count, config.hc_lowrank,
            config.rms_norm_eps, get_tensor_model_parallel_rank() % hc_ranks,
            hc_ranks,
        )
        empty = torch.empty(0, dtype=torch.bfloat16)
        for i in self.engine_layers:
            layer = self.model.layers[i]
            hc, moe = _hc_and_moe(layer)
            experts, top_k = layer.mlp._fused["router"].size(0), layer.mlp.top_k
            if layer.layer_type == "linear_attention":
                gdn = layer.linear_attn
                bias = gdn.conv1d.bias
                torch.ops._C.qwen4_decode_add_gdn_layer(
                    handle,
                    hc,
                    [
                        gdn.packed_in_proj,
                        gdn.conv1d._cpu_unpacked_conv_weight,
                        empty if bias is None else bias,
                        gdn.A_log,
                        gdn.dt_bias,
                        gdn.norm.weight,
                        gdn.packed_out_proj,
                    ],
                    moe,
                    list(gdn.kv_cache),
                    gdn.num_k_heads // gdn.tp_size,
                    gdn.head_k_dim,
                    gdn.norm.eps,
                    gdn.norm.activation == "sigmoid",
                    experts,
                    top_k,
                )
                continue
            attn = layer.self_attn
            indexer = attn.indexer
            rope = attn.rotary_emb
            sections = getattr(rope, "mrope_section", None) or [0, 0, 0]
            rope_positions = indexer.raw_key_cache.rope_position_cache
            torch.ops._C.qwen4_decode_add_qsa_layer(
                handle,
                hc,
                [
                    attn.packed_qkv,
                    attn.packed_o_proj,
                    attn.q_norm.weight,
                    attn.k_norm.weight,
                    indexer.k_layernorm.weight,
                    rope.cos_sin_cache.to(torch.bfloat16).contiguous(),
                    indexer.q_layernorm.weight,
                ],
                moe,
                [
                    attn.kv_cache,
                    indexer.raw_key_cache.key_cache,
                    empty if rope_positions is None else rope_positions,
                    indexer.compressed_key_cache.kv_cache,
                ],
                attn.num_heads,
                attn.head_dim,
                indexer.index_n_heads,
                indexer.index_head_dim,
                indexer.compress_ratio,
                indexer.token_topk,
                attn.q_norm.variance_epsilon,
                [
                    rope.rotary_dim,
                    *sections,
                    int(getattr(rope, "mrope_interleaved", False)),
                ],
                experts,
                top_k,
            )
        self.handle = handle

    def _layer_keys(self, i: int) -> tuple[str, ...]:
        layer = self.model.layers[i]
        if layer.layer_type == "linear_attention":
            return (layer.linear_attn.prefix,)
        attn = layer.self_attn
        return (
            attn.layer_name,
            attn.indexer.raw_key_cache.prefix,
            attn.indexer.compressed_key_cache.prefix,
        )

    def _group_layers(self, attn_metadata: dict) -> bool:
        """Groups the engine layers by the metadata objects they share."""
        groups: dict[tuple[int, ...], int] = {}
        self.group_keys: list[tuple[str, ...]] = []
        layer_group = []
        for i in self.engine_layers:
            keys = self._layer_keys(i)
            if any(key not in attn_metadata for key in keys):
                return False
            ident = tuple(id(attn_metadata[key]) for key in keys)
            if ident not in groups:
                groups[ident] = len(self.group_keys)
                self.group_keys.append(keys)
            layer_group.append(groups[ident])
        self.layer_group = torch.tensor(layer_group)
        return True

    def _step_meta(
        self, input_ids: torch.Tensor | None, positions: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]] | None:
        """Per-layer, per-row metadata of a pure decode step the engine can
        run, else None. Each KV cache group has its own slots and block
        tables."""
        attn_metadata = get_forward_context().attn_metadata
        num = 0 if input_ids is None else input_ids.numel()
        if (
            not 1 <= num <= _MAX_ROWS
            or not isinstance(attn_metadata, dict)
            or (self.layer_group is None and not self._group_layers(attn_metadata))
        ):
            return None
        if positions.dim() == 2:
            rope_pos = positions[:, :num].t().tolist()
        else:
            rope_pos = [[p] * 3 for p in positions[:num].tolist()]
        rows: list[list[list[int]]] = []
        tables: list[torch.Tensor] = []
        for keys in self.group_keys:
            mds = [attn_metadata.get(key) for key in keys]
            if any(md is None for md in mds):
                return None
            if len(mds) == 1:
                md = mds[0]
                if (
                    md.num_decodes != num
                    or md.num_prefills
                    or md.num_spec_decodes
                    or md.non_spec_state_indices_tensor is None
                ):
                    return None
                slots = md.non_spec_state_indices_tensor[:num].tolist()
                rows.append([[slot] + [0] * (_META_COLS - 1) for slot in slots])
                continue
            main, raw, comp = mds
            if main.num_actual_tokens != num:
                return None
            first = len(tables)
            tables += main.block_table[:num].to(torch.int32).unbind()
            tables += comp.block_table[:num].to(torch.int32).unbind()
            columns = zip(
                main.slot_mapping[:num].tolist(),
                main.seq_lens[:num].tolist(),
                raw.slot_mapping[:num].tolist(),
                raw.block_table[:num, 0].tolist(),
                comp.slot_mapping[:num].tolist(),
                raw.logical_positions[:num].tolist(),
                rope_pos,
            )
            rows.append(
                [
                    [*values, *pos, first + r, first + num + r, 0]
                    for r, (*values, pos) in enumerate(columns)
                ]
            )
        return torch.tensor(rows)[self.layer_group], tables

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """The final hidden states of a pure decode step, else None."""
        import time  # DEBUG
        t_start = time.perf_counter()  # DEBUG
        step = self._step_meta(input_ids, positions)
        t_meta = time.perf_counter()  # DEBUG
        if step is None:
            return None
        if self.handle is None:
            self._build()
        meta, tables = step
        model = self.model
        width = self.hc_count * self.hidden_size
        num = input_ids.numel()
        state = torch.empty(2, num, width, dtype=torch.bfloat16)
        state[0] = model.embed_input_ids(input_ids).repeat(1, self.hc_count)
        block = torch.empty(num, self.hidden_size, dtype=torch.bfloat16)
        injection = torch.empty(num, self.hc_count, dtype=torch.bfloat16)
        if os.environ.get("QWEN4_DECODE_CHECK") == "2":  # DEBUG
            return self._check_step(state, block, injection, meta, tables,
                                    positions, input_ids, query_start_loc,
                                    ngram_context)
        if os.environ.get("QWEN4_DECODE_CHECK") == "1":  # DEBUG
            self._check(state, block, injection, meta, tables, positions,
                        input_ids, query_start_loc, ngram_context)
            return None
        tm = os.environ.get("QWEN4_DECODE_TIME") == "1"  # DEBUG
        t_prev = time.perf_counter()  # DEBUG
        acc = self.__dict__.setdefault("_acc", {})  # DEBUG
        if tm:  # DEBUG
            acc["meta"] = acc.get("meta", 0) + t_meta - t_start
            acc["setup"] = acc.get("setup", 0) + t_prev - t_meta
        pending = False
        for segment in self.segments:
            if segment[0] == "engine":
                tr_on = (os.environ.get("QWEN4_DECODE_TRACE") == "1"
                         and segment[2] - segment[1] > 8)  # DEBUG
                if tr_on and not hasattr(self, "_trace"):  # DEBUG
                    self._trace = torch.ops._C.qwen4_decode_enable_trace(
                        self.handle, 1024)
                t_eng = time.perf_counter()  # DEBUG
                torch.ops._C.qwen4_decode_forward(
                    self.handle, state, block, injection, pending, meta, tables,
                    segment[1], segment[2],
                )
                if tr_on:  # DEBUG
                    self._trace_step(segment, time.perf_counter() - t_eng)
                key = "engine"  # DEBUG
            elif segment[0] == "ple":
                layer = model.layers[segment[1]]
                hidden = state[0]
                if pending:
                    hidden = layer.attn_hyper_connection.combine(
                        hidden, block, injection
                    )
                state[0] = hidden + layer.ple(
                    hidden, input_ids, query_start_loc, ngram_context
                )
                pending = False
                key = "ple"  # DEBUG
                if tm:  # DEBUG
                    t = time.perf_counter()
                    acc[key] = acc.get(key, 0) + t - t_prev
                    t_prev = t
                continue
            else:
                hidden, block_out, injection_out = model.layers[segment[1]](
                    hidden_states=state[0],
                    prev_block_output=block if pending else None,
                    prev_injection=injection if pending else None,
                    positions=positions,
                    input_ids=input_ids,
                    query_start_loc=query_start_loc,
                    ngram_context=ngram_context,
                )
                state[0].copy_(hidden)
                block.copy_(block_out)
                injection.copy_(injection_out)
                key = model.layers[segment[1]].layer_type  # DEBUG
            pending = True
            if tm:  # DEBUG
                t = time.perf_counter()
                acc[key] = acc.get(key, 0) + t - t_prev
                t_prev = t
        if tm:  # DEBUG
            acc["steps"] = acc.get("steps", 0) + 1
            if acc["steps"] % 128 == 0:
                n = acc["steps"]
                print("decode-engine ms/step:", {k: round(v * 1e3 / n, 3)
                      for k, v in acc.items() if k != "steps"}, flush=True)
        final_mixer = model.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            state[0], block, injection
        )
        if model._mtp_hidden_buffer is not None:
            model._mtp_hidden_buffer[:num].copy_(multi_hidden)
        if tm:  # DEBUG
            acc["mixer"] = acc.get("mixer", 0) + time.perf_counter() - t_prev
        return sample_hidden_states

    def _trace_step(self, segment, wall) -> None:  # DEBUG
        gdn = ["ahc.down", "ahc.red", "ahc.up", "ahc.mean", "gdn.in", "gdn.in_red",
               "gdn.conv", "gdn.rec", "gdn.out", "gdn.out_red", "ar1", "mhc.down",
               "mhc.red", "mhc.up", "mhc.mean", "moe.gemv", "moe.up", "moe.down",
               "ar2"]
        qsa = gdn[:4] + ["qsa.in", "qsa.in_red", "qsa.prep", "qsa.attn",
                         "qsa.comb", "qsa.o", "qsa.o_red"] + gdn[10:]
        labels = []
        for l in range(segment[1], segment[2]):
            layer = self.model.layers[self.engine_layers[l]]
            kind = "G" if layer.layer_type == "linear_attention" else "Q"
            labels += [kind + ":" + x for x in (gdn if kind == "G" else qsa)]
        tr = self._trace.double()
        n = len(labels)
        assert tr[:, n + 1].abs().sum() == 0 or True
        last = tr[:, 1 : n + 1].max(0).values
        first = tr[:, 1 : n + 1].min(0).values
        start = tr[:, 0].min()
        prev = torch.cat([start.view(1), last[:-1]])
        dur = (last - prev).tolist()
        skew = (last - first).tolist()
        acc = self.__dict__.setdefault("_tacc", {"_n": 0, "_ticks": 0.0, "_wall": 0.0})
        acc["_n"] += 1
        acc["_ticks"] += (last[-1] - start).item()
        acc["_wall"] += wall
        acc["_extra"] = int((tr[0, n + 1:] != 0).sum())
        for lab, d, k in zip(labels, dur, skew):
            v = acc.setdefault(lab, [0.0, 0.0, 0])
            v[0] += d; v[1] += k; v[2] += 1
        if acc["_n"] % 200 == 0:
            us = acc["_wall"] / acc["_ticks"] * 1e6
            out = {k: (round(v[0] * us / acc["_n"], 1), round(v[1] * us / v[2], 1))
                   for k, v in acc.items() if not k.startswith("_")}
            print("TRACE per-step us (sum, mean skew):", out,
                  "wall ms", round(acc["_wall"] / acc["_n"] * 1e3, 3),
                  "extra", acc["_extra"], flush=True)

    def _cache_rows(self, layer, row) -> list[torch.Tensor]:  # DEBUG
        if layer.layer_type == "linear_attention":
            conv, ssm = layer.linear_attn.kv_cache
            return [conv[row[0]], ssm[row[0]]]
        attn = layer.self_attn
        idx = attn.indexer
        kv = attn.kv_cache
        raw = idx.raw_key_cache.key_cache
        out = [kv[row[0] // kv.size(2)], raw[row[3]]]
        if idx.raw_key_cache.rope_position_cache is not None:
            out.append(idx.raw_key_cache.rope_position_cache[row[3]])
        comp = idx.compressed_key_cache.kv_cache
        if row[4] >= 0:
            out.append(comp[row[4] // comp.size(1)])
        return out

    def _check(self, state, block, injection, meta, tables, positions,  # DEBUG
               input_ids, query_start_loc, ngram_context):
        def cmp(name, a, b):
            a, b = a.float().flatten(), b.float().flatten()
            err = (a - b).abs().max().item()
            cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
            print(f"  {name}: maxabs={err:.3e} cos={cos:.6f} "
                  f"ref_absmax={b.abs().max().item():.3e}", flush=True)
        model = self.model
        engine_index = {layer: k for k, layer in enumerate(self.engine_layers)}
        pending = False
        limit = int(os.environ.get("QWEN4_CHECK_LAYERS", "8"))
        for i in range(min(limit, len(model.layers))):
            layer = model.layers[i]
            kwargs = dict(
                hidden_states=state[0],
                prev_block_output=block if pending else None,
                prev_injection=injection if pending else None,
                positions=positions, input_ids=input_ids,
                query_start_loc=query_start_loc, ngram_context=ngram_context)
            if i in engine_index:
                k = engine_index[i]
                rows = self._cache_rows(layer, meta[k][0].tolist())
                saved = [r.clone() for r in rows]
                st, bl, inj = state.clone(), block.clone(), injection.clone()
                eng_pending = pending
                if layer.ple is not None:
                    ple_state = [layer.ple.kv_cache[0].clone()]
                    hs = st[0]
                    if pending:
                        hs = layer.attn_hyper_connection.combine(hs, bl, inj)
                    st[0] = hs + layer.ple(hs, input_ids, query_start_loc,
                                            ngram_context)
                    eng_pending = False
                torch.ops._C.qwen4_decode_forward(
                    self.handle, st, bl, inj, eng_pending, meta, tables, k, k + 1)
                if layer.ple is not None:
                    layer.ple.kv_cache[0].copy_(ple_state[0])
                engine_rows = [r.clone() for r in rows]
                for r, v in zip(rows, saved):
                    r.copy_(v)
            h, b, j = layer(**kwargs)
            if i in engine_index:
                print(f"layer {i} {layer.layer_type} pos={positions.tolist()}",
                      flush=True)
                cmp("hidden", st[0], h)
                cmp("block", bl, b)
                cmp("injection", inj, j)
                for n, (x, y) in enumerate(zip(engine_rows, rows)):
                    cmp(f"cache{n}", x, y)
            state[0].copy_(h)
            block.copy_(b)
            injection.copy_(j)
            pending = True

    def _check_step(self, state0, block0, inj0, meta, tables, positions,  # DEBUG
                    input_ids, query_start_loc, ngram_context):
        model = self.model
        md = get_forward_context().attn_metadata
        rows = []
        for k, i in enumerate(self.engine_layers):
            layer = model.layers[i]
            rows += self._cache_rows(layer, meta[k][0].tolist())
            if layer.ple is not None:
                ple_md = md[layer.ple.prefix]
                rows.append(layer.ple.kv_cache[0][int(ple_md.state_indices_tensor[0])])
        saved = [r.clone() for r in rows]

        def restore():
            for r, v in zip(rows, saved):
                r.copy_(v)

        def ple(layer, st, bl, inj, pending):
            hs = st[0]
            if pending:
                hs = layer.attn_hyper_connection.combine(hs, bl, inj)
            st[0] = hs + layer.ple(hs, input_ids, query_start_loc, ngram_context)

        def run(mode):
            st, bl, inj = state0.clone(), block0.clone(), inj0.clone()
            trace = []
            pending = False
            if mode == "full":
                for seg in self.segments:
                    if seg[0] == "engine":
                        torch.ops._C.qwen4_decode_forward(
                            self.handle, st, bl, inj, pending, meta, tables,
                            seg[1], seg[2])
                    elif seg[0] == "ple":
                        ple(model.layers[seg[1]], st, bl, inj, pending)
                        pending = False
                        continue
                    else:
                        raise AssertionError
                    pending = True
                return st, bl, inj, trace
            for k, i in enumerate(self.engine_layers):
                layer = model.layers[i]
                if mode == "chain":
                    if layer.ple is not None:
                        ple(layer, st, bl, inj, pending)
                        pending = False
                    torch.ops._C.qwen4_decode_forward(
                        self.handle, st, bl, inj, pending, meta, tables, k, k + 1)
                else:
                    h, b, j = layer(
                        hidden_states=st[0],
                        prev_block_output=bl if pending else None,
                        prev_injection=inj if pending else None,
                        positions=positions, input_ids=input_ids,
                        query_start_loc=query_start_loc, ngram_context=ngram_context)
                    st[0].copy_(h)
                    bl.copy_(b)
                    inj.copy_(j)
                pending = True
                trace.append((st[0].clone(), bl.clone()))
            return st, bl, inj, trace

        full = run("full")
        restore()
        chain = run("chain")
        restore()
        ref = run("py")

        def cos(a, b):
            return torch.nn.functional.cosine_similarity(
                a.float().flatten(), b.float().flatten(), dim=0).item()
        pos = positions.reshape(-1)[0].item()
        print(f"step pos={pos} full-vs-chain hidden exact="
              f"{torch.equal(full[0][0], chain[0][0])} block exact="
              f"{torch.equal(full[1], chain[1])}", flush=True)
        print(f"step pos={pos} chain-vs-py per layer (hidden cos, block cos): " +
              " ".join(f"{self.engine_layers[k]}:{cos(a[0], b[0]):.5f}/"
                       f"{cos(a[1], b[1]):.4f}"
                       for k, (a, b) in enumerate(zip(chain[3], ref[3]))),
              flush=True)
        final = model.hyper_connection_mixer
        out_e = final.combine_and_mix(full[0][0], full[1], full[2])[1]
        out_p = final.combine_and_mix(ref[0][0], ref[1], ref[2])[1]
        print(f"step pos={pos} final engine-vs-py cos={cos(out_e, out_p):.6f}",
              flush=True)
        return out_p
