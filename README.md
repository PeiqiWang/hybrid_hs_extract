# hybrid_hs_extract

A small vLLM plugin that makes vLLM's official `extract_hidden_states` path
work on **Qwen3.5 hybrid** models.

## What problem this solves

vLLM ships an `extract_hidden_states` proposer plus a hidden-states KV
connector that dumps per-token auxiliary hidden states — useful, for example,
for collecting training data for EAGLE3-style speculative decoding drafts.

That path was written for a homogeneous dense-attention model. Qwen3.5 uses a
**hybrid** stack (linear / GDN-mamba layers interleaved with a few
full-attention layers), and the stock extract path breaks on it in three
places. This plugin runtime-patches those three spots so the dump path runs on
hybrid models without forking vLLM.

## The three fixes

1. **KV cache spec — avoid the MambaSpec page deadlock.**
   Each cache-only hidden-state "token" is `num_heads × head_size`, far larger
   than one attention token. If that page becomes the global maximum, vLLM
   tries to enlarge the `MambaSpec` page to match it — but
   `MambaSpec.page_size_bytes` is state-shaped and does not scale with
   `block_size`, so cache allocation deadlocks. The patch picks a cache-only
   `block_size` whose page equals the base attention page **after** hybrid
   alignment, sidestepping the enlargement entirely.

2. **Connector block-group selection.**
   Hybrid models produce multiple KV cache groups (mamba/linear, full
   attention, and the extract `cache_only` group). The stock connector
   hard-codes group `0`. The patch locates the actual `cache_only_layers`
   group and takes its block ids everywhere block ids are used.

3. **Per-layer slot mapping.**
   On hybrid models `slot_mappings` is a per-layer list/dict rather than a
   single tensor. The patch unpacks it per attention layer (aligned to
   `num_tokens`) before handing it back to the proposer.

## Install

```bash
pip install -e hybrid_hs_extract/
```

This registers a `vllm.general_plugins` entry point named `hybrid_hs_extract`.

## Usage

The plugin is inert unless explicitly enabled. Set the plugin name and the gate
environment variable when launching vLLM:

```bash
VLLM_PLUGINS=hybrid_hs_extract \
HYBRID_HS_EXTRACT_PATCH=1 \
vllm serve <checkpoint> ...        # your normal extract_hidden_states launch
```

| Variable | Effect |
|---|---|
| `VLLM_PLUGINS=hybrid_hs_extract` | Tells vLLM to load this plugin's entry point. |
| `HYBRID_HS_EXTRACT_PATCH=1` | Gate. Without it, `register()` is a no-op and no patches are installed. |
| `HYBRID_HS_EXTRACT_DEBUG=1` | Optional. Also installs tensor-stat probes on `propose` / `layer_forward` / `cache_update` / `save_kv_layer` (first few calls each) to diagnose the extract path. Prints `[hybrid-hs-extract][dbg]` lines. |

On startup you should see:

```
[hybrid-hs-extract] cache-only block_size=... target_page=... hidden_token=...
[hybrid-hs-extract] cache-only group idx=... block_size=... layers=[...]
[hybrid-hs-extract] installed hybrid extract_hidden_states patches
```

## Notes / limitations

- This is a **monkeypatch against vLLM internals**, not an upstream API. It
  targets specific classes (`CacheOnlyAttentionLayer`,
  `ExtractHiddenStatesProposer`, `ExampleHiddenStatesConnector`) and may need
  updating when vLLM's `extract_hidden_states` implementation changes.
- **Developed and tested against vLLM `0.20.2` (`0.20.2+cu129`, CUDA 12.9
  build).** Because it patches internal classes rather than a stable API, other
  vLLM versions may require adjustment.
- The patches are idempotent — `_install()` returns early if already applied.
- Tested against Qwen3.5 hybrid checkpoints. Other hybrid layouts that also
  expose a `cache_only_layers` group are likely to work, but are not verified.
