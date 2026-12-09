# H2O-Lightning-4B v1.4.2 CUDA validation

**Both `FLASH_ATTN` and `TRITON_ATTN` passed all four real-weight acceptance gates on NVIDIA H20-3e.** The endpoint served `h2oai/h2o-lightning-4b` at revision `708e93926a034195d908e033fcb796c55398a6f5` through the native JSON `POST /v1/systemone` route. The [measured run record](benchmarks/h2o-lightning-4b-h20-3e.json) includes the per-question results, token hashes and worker evidence. The [acceptance harness](../scripts/h2o_lightning_reference.py) defines the fixtures and pass criteria.

## Measured configuration

The Linux container used Python 3.10.13, PyTorch `2.13.0+cu129`, CUDA 12.9, stock vLLM `0.29.0+cu129` and Transformers 5.10.4. The published package requires Python 3.11 or newer. Each backend ran separately against the same verified export, shown as `$H2O_EXPORT` below.

```sh
vllm-jev serve "$H2O_EXPORT" --port 8797 --attention-backend FLASH_ATTN
vllm-jev serve "$H2O_EXPORT" --port 8798 --attention-backend TRITON_ATTN
```

The launch profile used eager, synchronous MRv1 pooling with a BF16 backbone, an unactivated `LAST` embedding and Triton Gated DeltaNet prefill. The configured context, batched-token budget and scheduled-token budget were each 40,960 tokens. The worker recorded a `float32` head and fused PyTorch SDPA `FLASH_ATTENTION` on both runs. The vLLM attention backend in each command selects the stock decoder path. The custom per-sequence path uses SDPA when a step includes bidirectional reads.

## Four acceptance gates

Errors below are maximum absolute differences in per-option probability. For the three official probes (six questions), the harness recovered the temperature-1 distribution from served probabilities using the release temperatures and zero Noul floors. It also compared served bidirectional probabilities with the temperature-adjusted anchors.

| Gate and measure | Criterion | `FLASH_ATTN` | `TRITON_ATTN` |
| --- | --- | ---: | ---: |
| 1. Bidirectional probes, raw anchor error | ≤ 0.05 | 0.0031728060743427267 | 0.0031728060743427267 |
| Calibrated anchor error | ≤ 0.05 | 0.0037413205003692385 | 0.0037413205003692385 |
| Raw bidirectional vs. causal separation | ≥ 0.05 | 0.09865385401279958 | 0.09478351695907183 |
| 2. Independent reference parity | ≤ 0.015 and all selections agree | 0.006829791617182807 | 0.006829791617182807 |
| 3. Serial vs. concurrent drift | ≤ 0.015 and all selections agree | 0.00694902371176398 | 0.002172494087273713 |
| 4. Worker evidence | Matching expanded IDs and an unequal-length mixed-mode step | Pass | Pass |

### Which reference supplied each answer

**Causal** reference outputs for text and receipt requests came from H2O's official v1.4.2 `h2o_lightning_shim.py` running on stock vLLM with `TWO_WAY=0` and the default release profile. [Pinned H2O shim](https://huggingface.co/h2oai/h2o-lightning-4b/blob/708e93926a034195d908e033fcb796c55398a6f5/h2o_lightning_shim.py)

**Bidirectional** reference outputs for the same requests came from an independent PyTorch implementation of the v1.4.2 reference using Transformers. Its maximum absolute error against the six official two-way release anchors was **0.002084**. Its maximum two-way vs. causal separation was **0.101748**. As a cross-check, its causal outputs agreed with all official shim selections, with maximum probability errors of **0.00722** on text and **0.003831** on the receipt. The official fork's two-way server was outside this comparison. [Release anchors and temperatures](https://huggingface.co/h2oai/h2o-lightning-4b/blob/708e93926a034195d908e033fcb796c55398a6f5/serve_config.json)

The native service and the corresponding reference agreed on every selection in both modes on both backends (answer agreement 1.0). Each fixed request included a Choice, a Noul and a Score. The largest reference discrepancy on both backends was the two-way receipt item-count question.

| Fixture | Mode | `FLASH_ATTN` max error | `TRITON_ATTN` max error |
| --- | --- | ---: | ---: |
| Text | Bidirectional | 0.005262574350301641 | 0.005262574350301641 |
| Text | Causal | 0.0026011007983902656 | 0.003913777303961696 |
| Release receipt image | Bidirectional | 0.006829791617182807 | 0.006829791617182807 |
| Release receipt image | Causal | 0.001845309373007975 | 0.003021622125169099 |

### Token identity and worker behavior

Expanded prompt token IDs matched the reference by SHA-256 in **4/4 fixtures on each backend**. Each digest covers the questions in request order, after expanding the image slots. Native and reference per-question lengths matched. Each request also reported the same aggregate input usage in serial and concurrent execution.

| Fixture | Tokens per question | Input tokens | Native and reference SHA-256 |
| --- | --- | ---: | --- |
| Text | 98, 106, 106 | 310 | `743c66b65d9fe031c6afd0b7936718314974fd5103fe8b8b75ee4138c7edfc98` |
| Receipt, 1 image | 487, 503, 499 | 1,489 | `e056d8f04b5afecbff16d667da1a3c621fceabf7481719cb02524d477584007e` |
| 2 images | 561, 577, 573 | 1,711 | `373bdf627fd2531a929dd1e07839f12bf1d1dccd17a43b211dc409e8226f35c7` |
| 4 images | 699, 715, 711 | 2,125 | `87379cf1f606c554c9aa2ad64a0fa4cddab3dc2ed83060b5cb69da6b97c5632d` |

Worker instrumentation captured the following real sequences in a single forward step inside each run's concurrent HTTP window. Entries are in worker order.

| Backend | Mode and expanded tokens for each sequence | Peak GPU memory (bytes) |
| --- | --- | ---: |
| `FLASH_ATTN` | causal 106, causal 106, bidirectional 561 | 136495516160 |
| `TRITON_ATTN` | bidirectional 577, bidirectional 573, bidirectional 98, bidirectional 106, bidirectional 106, causal 487 | 136527090688 |

Both modes on both backends completed a 40,944-token prompt, the 40,960-token context less the adapter's 16-token margin. Long-prompt serial vs. concurrent drift was 0.0 in all four comparisons. The harness also repeated bidirectional text and causal receipt requests after the mixed pass. All selections still agreed. Both backends rejected a generation-only `box` question with HTTP 422.

## Readiness and regression tests

With the bidirectional mode flag deliberately dropped, the readiness probe returned HTTP **503**, reporting `anchor error 0.09715, mode separation 0.00000`.

The following H20-3e run passed **303/303 tests**, with 0 skipped and 0 failed in 25.97 seconds. It exercised real vLLM 0.29.0 embed-only plugin discovery and the `SequencePooler`.

```sh
python3 -m pytest tests/test_h2o_lightning.py tests/test_request_validation.py tests/test_decision_template.py -q
```

## Scope

These measurements cover default-profile Choice, Noul and Score parity for the pinned v1.4.2 weights on Linux NVIDIA CUDA. The JSON adapter accepts inline PNG/JPEG images, including referenced assets, up to four per request. Serving requires complete prefills with prefix caching, chunked prefill and RadixFlow disabled. Mac, Windows, Linux CPU, Ascend, H2O v2, video, multipart requests, remote images and generation-only questions are outside the serving contract. Other hardware, longer contexts, H2O's OpenAI Decisions alias and conditional re-read, task accuracy and throughput are outside this evaluation.
