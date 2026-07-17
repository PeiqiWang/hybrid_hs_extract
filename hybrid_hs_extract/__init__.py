"""Make vLLM's official ``extract_hidden_states`` path work on Qwen3.5 hybrid.

vLLM ships an ``extract_hidden_states`` proposer + hidden-states KV connector
that dumps per-token auxiliary hidden states (e.g. for training EAGLE3-style
speculative decoders). That path assumes a homogeneous dense attention model
and breaks on Qwen3.5's hybrid stack (linear/GDN-mamba layers interleaved with
a few full-attention layers). This plugin runtime-patches three spots so the
dump path runs on hybrid models:

1. ``get_kv_cache_spec`` — pick a cache-only block size whose page equals the
   base attention page after hybrid alignment. Otherwise vLLM tries to enlarge
   the MambaSpec page to match the (much larger) hidden-state page and
   deadlocks, since MambaSpec.page_size_bytes is state-shaped and does not
   scale with block_size.
2. connector block-group selection — hybrid produces multiple KV cache groups;
   the stock connector hard-codes group 0, so we locate the actual
   ``cache_only_layers`` group and take its block ids everywhere.
3. per-layer slot mapping — on hybrid, ``slot_mappings`` is a per-layer
   list/dict rather than a single tensor; we unpack it per attention layer
   before handing it back to the proposer.

Gated by ``HYBRID_HS_EXTRACT_PATCH=1`` so importing the plugin has no effect
unless explicitly enabled. Set ``HYBRID_HS_EXTRACT_DEBUG=1`` to also install
tensor-stat probes used to diagnose the extract path.
"""

from __future__ import annotations

import os


def _debug_enabled():
    return os.environ.get("HYBRID_HS_EXTRACT_DEBUG") == "1"


def _tensor_stats(name, tensor):
    if tensor is None:
        return f"{name}=None"
    try:
        import torch

        with torch.no_grad():
            x = tensor.detach()
            if x.numel() > 1_000_000:
                x = x.reshape(-1)[:1_000_000]
            xf = x.float()
            return (
                f"{name}: shape={tuple(x.shape)} dtype={x.dtype} "
                f"absmean={float(xf.abs().mean()):.6g} "
                f"max={float(xf.abs().max()):.6g} "
                f"nonzero={float((xf != 0).float().mean()):.6g}"
            )
    except Exception as exc:  # noqa: BLE001
        return f"{name}: stats_failed={exc!r}"


def _find_cache_only_group(kv_cache_config):
    if kv_cache_config is None:
        return None
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
    for idx, group in enumerate(groups):
        names = getattr(group, "layer_names", ()) or ()
        if any("cache_only_layers" in name for name in names):
            return idx, group
    return None


def _select_group_block_ids(connector, all_group_block_ids):
    group_idx = getattr(connector, "_hybrid_hs_group_idx", None)
    if group_idx is None:
        return all_group_block_ids[0]
    return all_group_block_ids[group_idx]


def _install():
    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
    from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (  # noqa: E501
        ExampleHiddenStatesConnector,
        ExampleHiddenStatesConnectorMetadata,
    )
    from vllm.model_executor.models.extract_hidden_states import (
        CacheOnlyAttentionImpl,
        CacheOnlyAttentionLayer,
    )
    import torch
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        MLAAttentionSpec,
        get_kv_quant_mode,
    )

    if getattr(CacheOnlyAttentionLayer, "_hybrid_hs_patched", False):
        return

    def get_kv_cache_spec(self, vllm_config):
        # The original implementation uses self.block_size captured during
        # ExtractHiddenStatesModel construction. For hybrid qwen3.5, vLLM later
        # aligns cache_config.block_size upward to match GDN/mamba state pages.
        #
        # Do not blindly use the final attention block size for this layer:
        # each hidden-state "token" is K * hidden_size, much larger than one
        # attention token. If this page becomes the global maximum, vLLM tries
        # to enlarge MambaSpec to match it, but MambaSpec.page_size_bytes is
        # state-shaped and does not scale with block_size. Instead, choose a
        # smaller cache-only block size whose page equals the base attention
        # page after qwen hybrid alignment.
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        if cache_config.cache_dtype == "auto":
            kv_dtype = model_config.dtype
        else:
            kv_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]

        target_page_size = FullAttentionSpec(
            block_size=cache_config.block_size,
            num_kv_heads=model_config.get_num_kv_heads(parallel_config),
            head_size=model_config.get_head_size(),
            dtype=kv_dtype,
            kv_quant_mode=get_kv_quant_mode(cache_config.cache_dtype),
        ).page_size_bytes
        hidden_token_size = (
            self.num_heads
            * self.head_size
            * torch.empty((), dtype=self.kv_cache_torch_dtype).element_size()
        )
        if target_page_size % hidden_token_size != 0:
            raise NotImplementedError(
                "cache-only hidden-state token size does not divide target "
                "hybrid page size: target_page_size=%d hidden_token_size=%d"
                % (target_page_size, hidden_token_size)
            )
        block_size = target_page_size // hidden_token_size
        if block_size <= 0:
            raise RuntimeError("invalid cache-only block_size=%d" % block_size)
        print(
            "[hybrid-hs-extract] cache-only block_size=%d target_page=%d hidden_token=%d"
            % (block_size, target_page_size, hidden_token_size),
            flush=True,
        )
        return MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=self.num_heads,
            head_size=self.head_size,
            dtype=self.kv_cache_torch_dtype,
        )

    orig_connector_init = ExampleHiddenStatesConnector.__init__
    from vllm.v1.spec_decode.extract_hidden_states import ExtractHiddenStatesProposer

    orig_proposer_get_slot_mapping = ExtractHiddenStatesProposer._get_slot_mapping
    orig_proposer_propose = ExtractHiddenStatesProposer.propose

    def connector_init(self, vllm_config, role, kv_cache_config=None):
        orig_connector_init(self, vllm_config, role, kv_cache_config)
        found = _find_cache_only_group(kv_cache_config)
        if found is not None:
            idx, group = found
            self._hybrid_hs_group_idx = idx
            self._block_size = group.kv_cache_spec.block_size
            print(
                "[hybrid-hs-extract] cache-only group idx=%s block_size=%s layers=%s"
                % (idx, self._block_size, list(group.layer_names)),
                flush=True,
            )
        else:
            self._hybrid_hs_group_idx = None
            self._block_size = vllm_config.cache_config.block_size
            print(
                "[hybrid-hs-extract] cache-only group not found; fallback block_size=%s"
                % self._block_size,
                flush=True,
            )

    def build_connector_meta(self, scheduler_output):
        meta = ExampleHiddenStatesConnectorMetadata()
        for new_req in scheduler_output.scheduled_new_reqs:
            token_ids = new_req.prompt_token_ids or []
            filename = os.path.join(
                self._storage_path, f"{new_req.req_id}.safetensors"
            )
            block_ids = _select_group_block_ids(self, new_req.block_ids)
            meta.add_request(
                new_req.req_id,
                filename=filename,
                token_ids=token_ids,
                block_ids=block_ids,
                block_size=self._block_size,
            )
            self._request_filenames[new_req.req_id] = filename
            self._active_requests[new_req.req_id] = new_req
            self._req_blocks[new_req.req_id] = list(block_ids)

        cached_reqs = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached_reqs.req_ids):
            if req_id not in self._active_requests:
                continue

            new_block_ids = cached_reqs.new_block_ids[i]
            if new_block_ids is None:
                continue

            cached_req = self._active_requests[req_id]
            req_block_ids = self._req_blocks[req_id]
            block_ids = _select_group_block_ids(self, new_block_ids)
            req_block_ids.extend(block_ids)
            filename = os.path.join(self._storage_path, f"{req_id}.safetensors")
            meta.add_request(
                req_id=req_id,
                filename=filename,
                token_ids=cached_req.prompt_token_ids or [],
                block_ids=req_block_ids,
                block_size=self._block_size,
                new_req=False,
            )

        return meta

    def request_finished_all_groups(self, request, block_ids):
        return self.request_finished(request, _select_group_block_ids(self, block_ids))

    def proposer_get_slot_mapping(self, num_tokens, slot_mapping=None):
        slot_mappings = getattr(self, "_hybrid_hs_slot_mappings", None)
        if slot_mappings is not None and getattr(self, "attn_layer_names", None):
            if isinstance(slot_mappings, list):
                slot_mappings = slot_mappings[0]
            if isinstance(slot_mappings, dict):
                result = {}
                for name in self.attn_layer_names:
                    layer_slot_mapping = slot_mappings.get(name)
                    if layer_slot_mapping is None:
                        break
                    if layer_slot_mapping.shape[0] >= num_tokens:
                        result[name] = layer_slot_mapping[:num_tokens]
                    else:
                        self._slot_mapping_buffer[: layer_slot_mapping.shape[0]].copy_(
                            layer_slot_mapping
                        )
                        self._slot_mapping_buffer[
                            layer_slot_mapping.shape[0] : num_tokens
                        ].fill_(-1)
                        result[name] = self._slot_mapping_buffer[:num_tokens]
                else:
                    return result
        return orig_proposer_get_slot_mapping(self, num_tokens, slot_mapping)

    def proposer_propose(self, sampled_token_ids, target_hidden_states,
                         common_attn_metadata, slot_mappings=None):
        old_slot_mappings = getattr(self, "_hybrid_hs_slot_mappings", None)
        self._hybrid_hs_slot_mappings = slot_mappings
        try:
            return orig_proposer_propose(
                self,
                sampled_token_ids,
                target_hidden_states,
                common_attn_metadata,
                slot_mappings=slot_mappings,
            )
        finally:
            self._hybrid_hs_slot_mappings = old_slot_mappings

    if _debug_enabled():
        from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (  # noqa: E501
            extract_from_kv_cache,
        )
        from vllm.forward_context import get_forward_context
        orig_layer_forward = CacheOnlyAttentionLayer.forward
        orig_cache_update = CacheOnlyAttentionImpl.do_kv_cache_update
        orig_save_kv_layer = ExampleHiddenStatesConnector.save_kv_layer
        counts = {
            "propose": 0,
            "layer_forward": 0,
            "cache_update": 0,
            "save_kv_layer": 0,
            "build_meta": 0,
        }

        def _should_print(key, limit=8):
            counts[key] += 1
            return counts[key] <= limit

        def propose_debug(self, sampled_token_ids, target_hidden_states,
                          common_attn_metadata, slot_mappings=None):
            if _should_print("propose"):
                layer_slot_bits = []
                sm = slot_mappings[0] if isinstance(slot_mappings, list) else slot_mappings
                if isinstance(sm, dict):
                    for name in list(getattr(self, "attn_layer_names", [])):
                        layer_slot_bits.append(
                            _tensor_stats(f"slot_mappings[{name}]", sm.get(name))
                        )
                print(
                    "[hybrid-hs-extract][dbg] propose sampled_shape=%s num_aux=%s "
                    "common_slot=%s attn_layers=%s %s"
                    % (
                        tuple(sampled_token_ids.shape),
                        len(target_hidden_states),
                        _tensor_stats(
                            "common_slot",
                            getattr(common_attn_metadata, "slot_mapping", None),
                        ),
                        list(getattr(self, "attn_layer_names", [])),
                        " ".join(layer_slot_bits),
                    ),
                    flush=True,
                )
                for idx, hidden in enumerate(target_hidden_states):
                    print(
                        "[hybrid-hs-extract][dbg] propose "
                        + _tensor_stats(f"target_hidden[{idx}]", hidden),
                        flush=True,
                    )
            return proposer_propose(
                self,
                sampled_token_ids,
                target_hidden_states,
                common_attn_metadata,
                slot_mappings=slot_mappings,
            )

        def layer_forward_debug(self, to_cache):
            if _should_print("layer_forward"):
                try:
                    forward_context = get_forward_context()
                    slot_mapping = getattr(forward_context, "slot_mapping", None)
                    layer_slot = (
                        slot_mapping.get(self.layer_name)
                        if isinstance(slot_mapping, dict)
                        else None
                    )
                except Exception:  # noqa: BLE001
                    layer_slot = None
                print(
                    "[hybrid-hs-extract][dbg] layer_forward layer=%s %s %s"
                    % (
                        self.layer_name,
                        _tensor_stats("to_cache", to_cache),
                        _tensor_stats("layer_slot", layer_slot),
                    ),
                    flush=True,
                )
            return orig_layer_forward(self, to_cache)

        def cache_update_debug(self, layer, to_cache, kv_cache, slot_mapping):
            do_print = _should_print("cache_update")
            if do_print:
                print(
                    "[hybrid-hs-extract][dbg] cache_update_before layer=%s %s %s %s"
                    % (
                        getattr(layer, "layer_name", None),
                        _tensor_stats("to_cache", to_cache),
                        _tensor_stats("kv_cache", kv_cache),
                        _tensor_stats("slot_mapping", slot_mapping),
                    ),
                    flush=True,
                )
            out = orig_cache_update(self, layer, to_cache, kv_cache, slot_mapping)
            if do_print:
                try:
                    extracted = extract_from_kv_cache(
                        kv_cache, slot_mapping, min(to_cache.shape[0], 16)
                    )
                except Exception as exc:  # noqa: BLE001
                    extracted = None
                    print(
                        "[hybrid-hs-extract][dbg] cache_update_extract_failed %r" % exc,
                        flush=True,
                    )
                print(
                    "[hybrid-hs-extract][dbg] cache_update_after layer=%s %s"
                    % (
                        getattr(layer, "layer_name", None),
                        _tensor_stats("extract16", extracted),
                    ),
                    flush=True,
                )
            return out

        def save_kv_layer_debug(self, layer_name, kv_layer, attn_metadata, **kwargs):
            if _should_print("save_kv_layer"):
                try:
                    connector_metadata = self._get_connector_metadata()
                    reqs = list(getattr(connector_metadata, "requests", []))
                    req_bits = []
                    for req in reqs:
                        hidden = extract_from_kv_cache(
                            kv_layer,
                            req.slot_mapping,
                            min(req.token_ids.shape[0], 16),
                        )
                        req_bits.append(
                            "req=%s tokens=%s slot=%s %s"
                            % (
                                req.req_id,
                                tuple(req.token_ids.shape),
                                _tensor_stats("slot", req.slot_mapping),
                                _tensor_stats("extract16", hidden),
                            )
                        )
                except Exception as exc:  # noqa: BLE001
                    req_bits = [f"req_stats_failed={exc!r}"]
                print(
                    "[hybrid-hs-extract][dbg] save_kv_layer layer=%s cache_layers=%s %s %s"
                    % (
                        layer_name,
                        list(getattr(self, "cache_layers", [])),
                        _tensor_stats("kv_layer", kv_layer),
                        " | ".join(req_bits),
                    ),
                    flush=True,
                )
            return orig_save_kv_layer(
                self, layer_name, kv_layer, attn_metadata, **kwargs
            )

        ExtractHiddenStatesProposer.propose = propose_debug
        CacheOnlyAttentionLayer.forward = layer_forward_debug
        CacheOnlyAttentionImpl.do_kv_cache_update = cache_update_debug
        ExampleHiddenStatesConnector.save_kv_layer = save_kv_layer_debug
        print("[hybrid-hs-extract][dbg] installed debug probes", flush=True)
    else:
        ExtractHiddenStatesProposer.propose = proposer_propose

    ExtractHiddenStatesProposer._get_slot_mapping = proposer_get_slot_mapping

    CacheOnlyAttentionLayer.get_kv_cache_spec = get_kv_cache_spec
    CacheOnlyAttentionLayer._hybrid_hs_patched = True

    ExampleHiddenStatesConnector.__init__ = connector_init
    ExampleHiddenStatesConnector.build_connector_meta = build_connector_meta
    ExampleHiddenStatesConnector.request_finished_all_groups = request_finished_all_groups
    SupportsHMA.register(ExampleHiddenStatesConnector)

    print("[hybrid-hs-extract] installed hybrid extract_hidden_states patches", flush=True)


def register():
    if os.environ.get("HYBRID_HS_EXTRACT_PATCH") != "1":
        return
    _install()
