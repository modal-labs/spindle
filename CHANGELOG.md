# Changelog

Notable changes to Spindle, following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [semantic versioning](https://semver.org/). Before 1.0, a minor release (0.x.0) can change config defaults or deployment behavior; a patch release (0.x.y) only fixes bugs. Each release is tagged `vX.Y.Z` and published as a GitHub Release.

## Unreleased

### Added

- A full-weight sampler replica can run multiple SGLang data-parallel groups. For example, set `inference_gpus_per_node=4` and `dp_size=2` to run two groups on two GPUs each. Spindle sets `tp_size` to the GPUs per group, and autoscaling counts `max_running_requests` for each group.
- Add `qwen35-9b-vision-lora-16k`, a Qwen3.5-9B LoRA recipe that trains on prompts with images. Send images as `ImageChunk`s in `ModelInput`, for training and for sampling, or as base64 `image_url` parts in OpenAI chat messages; the vision tower stays frozen. See [Image inputs](docs/deployment-configs.md#image-inputs).
- Add `qwen38-27b-vision-lora-16k`, the same image support on Qwen3.8-27B.
- Add `qwen4-35b-a3b-vision-lora-16k`, the same image support on Qwen4-35B-A3B.
- `ergo-lora-256k`: experimental Amazon Ergo LoRA with 256K context on B300. Adapters train attention and the shared expert, and routed experts stay frozen. The BF16 trainer runs on four 8xB300 nodes, and each sampler replica runs on 8xB300 with routed experts quantized to MXFP8 at load. The recipe allows sampling mask and probability capture for [score centering](docs/sampler-replay.md).
- Model weights can come from a read-only volume, including one in another Modal environment. Set `platform.storage.assets_read_only` to `True`, and `platform.storage.assets_environment` if the volume is in another environment. Spindle then checks that every weight file is present instead of downloading them. A volume in another environment must be read-only.
- Experimental: Loom recipes can train on several GB200 hosts that share one NVLink fabric, up to 18. Set `trainer_gpu` to `GB200`, `trainer_gpus_per_node` to 4, `trainer_nodes` to the host count and `trainer_image` to `loom-v0.3.4-arm64`. `cp`, `ep` and `fsdp` count GPUs across all hosts. See [Train on several GB200 hosts](docs/loom.md#train-on-several-gb200-hosts).

### Changed

- Rollout workers now save stability data after checking the sampled weight version. Rejected attempts no longer overwrite a sequence's replay data.
- LoRA sampler pools now run on Stitch 0.1. The pool's app is named `stitch-<frontend>-lora-<recipe>`, for example in `modal app logs`. Replicas copy each published adapter to local disk before it is sampled, and keep the newest three versions of each model that is still training; an older version is copied again when you sample it. The first deploy moves the recipes you list, and the frontend stops each old pool once it is idle. Other recipes keep their existing pools. The first replica after an upgrade compiles its kernels again.
- LoRA sampler replicas mount Volumes read-only. If a recipe writes SGLang profiles to a Volume, set `SGLANG_TORCH_PROFILER_DIR` to a local directory and [copy the traces out](docs/profiling.md#profile-the-sampler). `spindle deploy` now rejects LoRA recipes that set `inference_rdma` or more than one SGLang tokenizer worker. It also rejects an `SGLANG_PLUGINS` value in `inference_env` that leaves out `spindle`, because SGLang would then serve the base model without your adapters.
- `spindle deploy` rejects a recipe name that would make an app name longer than 63 characters before it deploys anything. With the default frontend name, a LoRA recipe name can have 43 characters.
- LoRA samplers now queue at least 16 requests, because each new replica warms up with 16 at once. A lower `sglang_cfg.max_queued_requests` is raised to 16, and the pool's deploy logs a warning.
- SGLang now chooses a data-parallel rank for independent samples. Grouped samples and conversation turns with a shared prefix keep their rank affinity within each sampler replica. The first deploy refreshes multi-rank samplers for the recipes you list. Other recipes keep serving with their existing samplers.
- With SGLang attention data parallelism (`attn_dp_size`, or `dp_size` with `enable_dp_attention`), `sglang_cfg.max_running_requests` now defaults to 32 per attention rank, because SGLang divides it among the ranks. Before, it was 32 for the whole replica. An explicit limit must allow at least one request per rank. The default autoscaling target counts only whole slots per rank. Spindle now rejects multi-rank data parallelism for LoRA at deploy time because SGLang cannot load adapter versions on demand in that mode. Scale out with `inference_max_replicas` instead.
- The OpenAI-compatible chat API takes images only as base64 data URLs, and only on configs that accept image inputs. Image links, file paths, video parts and audio parts now fail with a 400. Before, Qwen3.5 samplers fetched the link or opened the path.
- The [Loom recipes](docs/loom.md) now use Loom 0.3.4. In custom Loom recipes, set `trainer_image = "loom-v0.3.4"`. The Tinker client API is unchanged.
- New Loom adapters that train routed experts now start with all per-expert factors at zero. The same seed gives different results than before. Existing checkpoints still load.
- Each Loom recipe now lists its parallelism and microbatch size in a typed `LoomConfig`. In custom recipes, remove `dp` and set `cp`, `ep` and `fsdp` only when greater than 1. Each GPU processes whole documents independently by default. To keep splitting documents across GPUs, set `cp` to the GPU count. Set `ep` explicitly to keep sharding experts.
- For [custom Qwen3.5 text checkpoints](docs/deployment-configs.md#text-only-qwen35-checkpoints), remove `loom_cfg.preset` and keep the full commit SHA in `weights_revision`.
- On B300, Loom now uses MXFP4 weights and MXFP8 activations (W4A8) for GPT-OSS and DeepSeek V4.1 Flash routed experts. This changes training numerics. Sampler settings are unchanged.
- Loom skips optimizer updates for adapters with no active targets. A fully masked batch leaves the weights, Adam moments and step counter unchanged.
- Loom training checkpoints now save Adam state for each adapter parameter. Load weights from `hf_peft_lora_v1` checkpoints with `create_training_client_from_state` to start with a fresh optimizer. The earlier `loom.native.v1` format is no longer supported.
- Loom now writes sampler weights directly from shared memory to one `adapter_model.safetensors` file. The trainer logs how long each publish step takes.

### Fixed

- A LoRA client following the latest weights now sees a completed save even if the trainer could not notify the sampler pool.
- Sampling retries the requested LoRA version if a storage refresh interrupts a reload after eviction. Streaming requests retry only before the first token.
- A sampling request the sampler cannot serve, such as a prompt over the context length or an image it cannot decode, now fails once with category `user`. Before, it ran three times and failed after about 10 seconds with category `server`.
- On Miles LoRA recipes, a training request the trainer rejects before running it, such as a datum over the context length or with mismatched target lengths, no longer fails other clients' requests that were batched with it.
- Training usage now counts image positions for an `ImageChunk` sent without `expected_tokens`.
- Retrying a LoRA sampler export after a failed storage commit now commits again before reporting success. Before, the retry could skip the commit if a newer version had been written locally. The retry also fails if the stored files are missing or damaged.
- Loom now flushes at least every 512 MiB per sampler export. If shared memory runs out on Linux, the export fails and the trainer stays up.
- Requests for external weight download links now return HTTP 404 if a snapshot file is missing or truncated.
- If a Loom sampler export process is killed, the trainer now starts a new one and retries the export. Before, every later export failed until the trainer restarted.
- Loom now exports the correct sampler target names when an Inkling recipe uses a model alias.

## 0.2.0 - 2026-12-18

This release adds six Loom recipes, parallel sampler exports and support for resuming compatible Miles training runs on Loom.

### Added

- Loom can load [flat Qwen3.5 text checkpoints](docs/deployment-configs.md#text-only-qwen35-checkpoints) with a custom vocabulary when you set `"loom_cfg.preset": "qwen3.5-text"` in `overrides` and pin `weights_revision` to the full Hugging Face commit SHA.
- The `qwen35-0-8b-lora-32k-loom` recipe trains Qwen3.5 0.8B on two B300s. Each GPU processes whole documents up to 32,768 tokens. The trainer supports eight LoRA adapters and up to eight simultaneous sampler exports across different adapters.
- [Loom](docs/loom.md) adds Qwen4 recipes at 64K and 256K, DeepSeek-V4.1-Flash-1214 at 128K and 256K, and Inkling-2-Small at 128K. These recipes allow sampling mask and probability capture for [score centering and replay](docs/sampler-replay.md).
- Loom can restore compatible Miles v0.2.0 distributed checkpoints.

### Changed

- New Loom training checkpoints store the adapter in Hugging Face PEFT format and optimizer state separately. Loom still reads earlier Loom checkpoints.
- Loom serializes checkpoints and sampler weights in background processes after capture. Set `sampler_persistence_concurrency` to control how many different adapters can publish at once. Wait for each save future before using its output or stopping the trainer.

## 0.1.17 - 2026-12-18

This release adds Loom 0.2.0 as an opt-in LoRA backend, supports Python 3.13, and speeds up large-K multi-target cross-entropy training and CSR tensor transport.

### Added

- [Loom 0.2.0](docs/loom.md) is an opt-in LoRA backend for GPT-OSS, Qwen3 and Qwen3.5. Select Loom in the deployment picker or deploy a recipe ending in `-loom`. Existing recipes and `spindle deploy --all` keep their current backends.
- You can install Spindle, deploy models and use scoped runs with Python 3.13. Python 3.12 remains supported. GPU workers import the Spindle source under the Python version bundled in their image.

### Changed

- Multi-target `cross_entropy` training (2-D `target_tokens` and `weights`, such as knowledge distillation over many candidates per position) now packs response rows into one chunked vocabulary-parallel pass on Miles, gathers per-datum logprobs in one transfer (including across context-parallel ranks), and keeps CSR tensors and protobuf logprob responses in NumPy arrays from API ingress through trainer output encoding.

## 0.1.16 - 2026-12-17

This release adds images for text-only Qwen3.5 checkpoints.

### Added

- Text-only Qwen3.5 checkpoints, saved from `Qwen3_5ForCausalLM` with a flat `qwen3_5_text` config, train with native or Megatron Bridge LoRA and serve LoRA adapters. Use the `miles-v0.2.0-9231c96` trainer image and the `sglang-v0.5.23-6ce41f3` sampler image. Bridge training now runs in BF16 even when the checkpoint was saved in FP32. See [deployment configs](docs/deployment-configs.md#text-only-qwen35-checkpoints).

## 0.1.15 - 2026-12-15

This release adds a 64K Qwen3.6-35B-A3B LoRA recipe for B300, serves the DeepSeek-V4.1-Flash 1214 and 128K sampler experts in MXFP4 again, makes LoRA weight syncs faster, and removes the 100-request cap on full-parameter samplers.

### Added

- `qwen36-35b-a3b-lora-64k`: Qwen3.6-35B-A3B LoRA with 64K context on B300. The trainer runs on 4xB300, and each sampler replica runs on one B300 with TRT-LLM attention.

### Changed

- Publishing a LoRA adapter for the sampler hashes its files while copying them instead of before, so each weight sync finishes sooner.
- `deepseek-v41-flash-1214-lora-64k` and `deepseek-v41-flash-lora-128k` serve routed experts in native MXFP4 again, now that the sampler releases each adapter file after loading it. RL weight syncs work. Both samplers run on Blackwell only, and the 128K sampler needs 4xB300 instead of 8.

### Fixed

- Full-parameter samplers now run as many concurrent requests as `sglang_cfg.max_running_requests` allows. The replica's weight-sync proxy capped each one at 100, so a 256-sample Qwen3.6-35B-A3B rollout ran in waves on one replica.

## 0.1.14 - 2026-12-14

This patch release fixes RL on `deepseek-v41-flash-1214-lora-64k` and `deepseek-v41-flash-lora-128k`, which stalled after the first weight sync in 0.1.13.

### Fixed

- RL on `deepseek-v41-flash-1214-lora-64k` and `deepseek-v41-flash-lora-128k` no longer stalls once the trainer publishes a new adapter. With native MXFP4 experts, SGLang kept each loaded adapter file open, so the sampler could not reload the adapter volume and every request for the latest policy failed. Both samplers serve experts in FP8 again: the 1214 sampler can also run on H200, and the 128K sampler is back on 8xB300.

## 0.1.13 - 2026-12-14

This release adds a 64K LoRA recipe for DeepSeek-V4.1-Flash-1214, moves the `deepseek-v41-flash-lora-128k` sampler to 4xB300, and fixes score-centering and router-replay `forward_backward` calls that timed out while waiting to fetch sampler captures.

### Added

- `deepseek-v41-flash-1214-lora-64k`: DeepSeek-V4.1-Flash-1214 LoRA with 64K context. Like `deepseek-v41-flash-1017-lora-64k`, it trains on B300 or B200. Its sampler also runs on B300 or B200 only, serving the routed experts in native MXFP4, which makes a 64K sample about 40% faster.

### Changed

- `deepseek-v41-flash-lora-128k` now serves rollouts on 4xB300 (`sglang-v0.5.23-0c95f1a`) with native NVFP4 experts, peer-sharded GPU Engram, TRT-LLM attention, breakable prefill CUDA graphs, HiCache (`hicache_ratio=0.75`), and Blackwell `triton_v2` multi-LoRA decode.

### Fixed

- Score centering and router replay no longer fail `forward_backward` with `capture_fetch ... TimeoutError` under large long-context batches. The 60 s timeout now applies to each capture read once it starts, not to time spent waiting in the queue.

## 0.1.12 - 2026-12-11

This patch release fixes a context-parallel backward collective deadlock on `allgather_cp` Miles trainers when any CP rank holds zero response tokens, and switches `deepseek-v41-flash-lora-128k` to packed `thd` micro-batches.

### Changed

- `deepseek-v41-flash-lora-128k` now trains with `qkv_format="thd"` and dynamic batch packing (`max_tokens_per_gpu=65536`, `131,072` tokens across `CP=2`) instead of one `bshd` row per micro-batch.

### Fixed

- Context-parallel Miles trainers using `allgather_cp` (such as `deepseek-v41-flash-lora-128k`) no longer deadlock during backward when a CP rank holds zero response tokens in a micro-batch (for example on odd batches padded with a 2-token `pad_slot_rows` row or short-response datums).

## 0.1.11 - 2026-12-10

This release adds LoRA recipes for Inkling-2-Small (8K and 64K), Inkling-2-Mini (8K, 128K, and 256K), Qwen4-35B-A3B (16K, 32K, and 64K), and DeepSeek-V4.1-Flash (8K Blackwell), and introduces the unified `sglang-v0.5.23-0c95f1a` (`-qwen4`) sampler images with Blackwell SM100 multi-LoRA decode kernels and native `cache_wait` routing preserved. It also adds `save_weights_external` PEFT exports, server-side stability info capture, asynchronous Miles v0.2.0 checkpoint persistence, faster empty-slot Qwen training, parallel LoRA sampler cold starts, and the Kimi K2.6 / DeepSeek-V3.1 prefix-cached MLA logprob fix.

### Added

- `save_weights_external` saves a LoRA adapter as PEFT adapter files, and `get_external_weights_urls` returns signed download URLs for it. The stock `tinker checkpoint download` and `tinker checkpoint push-hf` commands work against Spindle for `external_weights` paths. See [Downloading LoRA weights](docs/deployment-configs.md#downloading-lora-weights).

- Add `deepseek-v41-flash-lora-8k-b300`, a Blackwell 8K LoRA recipe for DeepSeek-V4.1-Flash that uses `sglang-v0.5.23-0c95f1a` with `triton_v2` SM100 FP8 dense LoRA decode.

- Add Qwen4-35B-A3B text LoRA recipes for 16K, 32K, and 64K contexts, with DAPO and checkpoint-restore reference definitions.

- Inkling-2-Small has a 64K attention/unembedding LoRA recipe with context-parallel FlashAttention on an eight-B300 trainer and a separate eight-B300 sampler.

- Inkling-2-Mini 128K and 256K attention/unembedding LoRA recipes use context-parallel B300 trainers and a separate B200 sampler.

- Experimental Inkling-2-Mini attention and unembedding LoRA on separate single-B200 trainer and sampler nodes. Create clients with `train_mlp=False`; experts stay frozen.

- `inference_rdma=True` allocates a full GPU node for a sampler and honors `platform.modal.exclude_reserved_capacity`.

- Experimental Inkling-2-Small attention and unembedding multi-LoRA on an eight-B300 trainer, with a separate sampler. Routed experts stay frozen; create clients with `train_mlp=False`.
- Head+tail score centering (`arXiv:2609.20807` Eq. 14) supports unfiltered full-vocabulary sampling (`top_k == -1`, `top_p == 1.0`, `temperature >= 1e-6`) for `score_centered`, `score_centered_tis`, and `score_centered_mis` on Miles trainers without clamping `top_k`. `sampling_probabilities_mode` defaults to `"auto"` on recipes (selecting `"top_k"` for unfiltered sampling and `"support"` for bounded filtered sampling, while rejecting unbounded `top_p < 1.0` at `/api/v1/asample`). Training delegates head+tail estimation to Miles's `score_centering` module with `loss_fn_config["head_tail"] = 1.0`.
- `spindle.ServiceClient` and `spindle.tinker.modal_proxy_headers` attach Modal proxy-auth headers automatically for trusted HTTPS `*.modal.run` and `*.modal.direct` origins when `MODAL_PROXY_*` environment variables are set, or for any `base_url` when `modal_key` and `modal_secret` are passed explicitly.
- Server-side stability info capture stores MoE routed experts, sampling masks, and sampling support logprobs off the client RPC hot path in per-session Modal Dicts, keyed by `sequence_id` and referenced from training via `Datum.with_provenance`. Set per-field policies (`off`, `allowed`, `default`) and `sampling_mask_top_k` in `BaseConfig.stability_info`; stock Tinker SDK clients pass `record_stability_info=True`, while `spindle.tinker` (`ServiceClient`, `TrainingClient`, `SamplingClient`, and builder helpers) accepts `StabilityInfo(...)` for Spindle-exclusive fields.
- Incremental routed-expert capture accepts `routed_experts_start_len` on `StabilityInfo` and `StabilitySamplingClient.sample()` / `sample_async()` so multi-turn trajectories capture only new turn routes without re-reading earlier prefix tokens from SGLang.
- Miles v0.2.0 LoRA trainers support asynchronous checkpoint persistence and remote rank-0 sampler publishing. Checkpoints capture detached host snapshots on the GPU lane and write DCP shards directly into the checkpoint directory on a background concurrency group, so other models keep training without waiting for storage writes. Set `checkpoint_persistence_concurrency` on a `BaseConfig` (default `1`) to control how many checkpoint saves persist at once.

### Changed

- Add `sglang-v0.5.23-0c95f1a` (SGLang v0.5.23 with automatic SM100 multi-LoRA decode in `triton_v2` and `lora_cutedsl`) and rebase `qwen35-9b-instruct-lora-16k-dp2`, `qwen35-9b-lora-{16k,16k-single,2k}`, `qwen36-35b-a3b-lora-32k`, `qwen38-27b-lora-{16k,16k-b200,64k,128k,256k}`, `glm53-flash-lora-64k`, `glm53-flash-lora-48k-b300`, and `qwen4-35b-a3b-lora-{16k,32k,64k}` (via `sglang-v0.5.23-0c95f1a-qwen4` with checkpoint FP4 K/V round-trip intact) onto it with native `cache_wait` routing preserved. Speculative-decoding, routed-expert-capture, and H200-only configs keep their existing `sglang-v0.5.23` image pins.
- LoRA samplers now start in parallel with the trainer instead of waiting for trainer initialization to finish, cutting cold-start time before the first sampling batch.
- Qwen LoRA recipes that trained on `miles-v0.2.0-e814245` now train on `miles-v0.2.0-9e5c16c`, which skips adapter slots that have no tokens in a batch. On Qwen3-4B with one of 8 slots in use, a `forward_backward` at 2,048 tokens per GPU takes 0.53 s instead of 0.85 s. Log-probabilities and losses are unchanged, and checkpoints saved on `miles-v0.2.0-e814245` restore on the new image. The GPT-OSS, Kimi K3 and Nemotron-3 Nano recipes stay on `miles-v0.2.0-e814245`.

### Removed

- Removed `spindle.sample_with_replay`, `spindle.replay`, and the client pass-through `return_routed_experts` / `return_sampling_mask` / `return_sampling_probabilities` sampling flags in favor of server-side `record_stability_info` and `Datum.with_provenance`.

### Fixed

- Kimi K2.6 and DeepSeek-V3.1 samplers return correct log-probabilities for tokens prefilled after a cached prefix. MLA prefill merged the cached prefix and the new tokens with base-2 log-sum-exp values read as natural logs, so those tokens got slightly wrong attention and long sequences scored too low. This happened on Kimi K2.6 in prefill batches over 8,192 tokens, and on DeepSeek-V3.1 after every prefix-cache hit. `kimi-k26-lora-32k`, `kimi-k26-lora-128k`, `deepseek-v31-lora-32k` and `deepseek-v31-lora-32k-b300` now use `sglang-v0.5.23-bd07e3b`.
- `spindle deploy --refresh-trainer` now drains trainers still running the old trainer app, so new training runs start on the refreshed app even when the recipe is unchanged.
- Rolling deploys now track trainer revisions by recipe settings rather than Modal image ID, so updating a recipe drains stale running trainers, cancels queued stale trainers immediately, and routes new training runs onto fresh trainers. Scaling `trainer_max_instances` keeps healthy running trainers in place.
- Miles `score_centered` and `mis` losses reconstruct zigzag-sharded rollout log probabilities under all-gather context parallelism, and Miles clears loss masks on data-parallel and sequence-alignment padding tokens so DRO does not train on synthetic tokens.
- LoRA sampler containers now run a background health watchdog against SGLang's `/health` endpoint and retire replicas after four consecutive failed probes, and sampler child supervisors retire the container when either process exits unexpectedly.
- Sampler pools reuse the image `spindle deploy` prebuilds when your local Modal config pins an `image_builder_version` that differs from the environment's, instead of rebuilding it on the first sampling request.

## 0.1.10 - 2026-12-03

A Spindle server now serves Tinker's OpenAI-compatible API, so a stock OpenAI client can sample base models and saved checkpoints. Named sampling checkpoints open from a fresh deployment, sampling requests reach the samplers sooner, and the Beam recipe trains at 64K context.

### Added

- A Spindle server serves Tinker's OpenAI-compatible API at `/oai/api/v1/chat/completions` and `/oai/api/v1/completions`, so a stock OpenAI client can sample base models and saved checkpoints. It accepts the API key as a bearer token, streams replies, and returns token IDs on request. It serves LoRA configs; full-parameter configs and scoped runs do not support it yet.
- Megatron full-parameter training accepts `[T, K]` candidate targets and weights, including mixed candidate counts in one batch, for scoring and custom losses. Candidate scores share one vocabulary softmax in both the chunked output head and tensor-parallel path.
- A guess-the-number reference workload trains through the stock Tinker SDK and records game reward, success rate, timings and sampling/training KL. Its typed workload settings include the tokenizer pins and total steps. An optional save/train-ahead/restore schedule tests checkpoint continuation with optimizer state. Plots distinguish retained and discarded updates. An evaluation-only mode repeats the same seeded step-0 evaluation and plots its distribution across image pairs.
- The shared-server example serves Kimi K3, GLM-5.3 Flash, Nemotron 3.5 Super VL and Beam.

### Changed

- The Beam LoRA recipe trains at 64K context. `beam-501b-a23b-lora-5k` becomes `beam-501b-a23b-lora-64k`, on the same hardware and images, and its trainer uses fused attention. The reference-run index adds a 41-update run of the 64K recipe.
- Sampling requests start sooner. The `execute_sample` workers reuse their connection to the sampler pool instead of opening one per request, which took about 0.1 s. The frontend and the `execute_sample` workers each keep two idle CPU containers while in use, so a burst of requests no longer waits for new containers. A request with more than 100 samples now sends them all at once instead of 100 at a time.
- DeepSeek-V4.1-Flash DSPARK samplers run at most 64 requests at a time, the size of their decode CUDA graphs, and queue at most 8 more. Past that, a replica answers busy, and the router retries the request on another replica.
- Reference-run index entries now record the configured sampler image in `inference_image` and drop the redundant `miles_commit` field.
- `gpt-oss-20b-lora-32k` and `gpt-oss-20b-lora-64k` train on `miles-v0.2.0-e814245` and sample on `sglang-v0.5.23-e003cf9`. To restore a checkpoint saved on their previous Miles v0.1.1 image, set `trainer_image` back to `miles-v0.1.1-52a7a99`; Miles v0.2.0 uses a different checkpoint format.
- Tinker SDK clients now use the SDK's default pyqwest HTTP transport. Spindle used to switch them to httpx's HTTP/2 client, which received long-polled sampling results up to a second late when many requests were in flight.
- The DeepSeek-V4.1-Flash 32K and 64K recipes sample on `sglang-v0.5.23-a1e4ba6`. With DSPARK speculative decoding, their samplers used to give up on a CUDA graph for draft metadata on their first requests and prepare it more slowly for the rest of their life. Decode steps at small batch sizes take about 5% less time. Samplers switch over at their next deploy.
- `qwen35-4b-fft-64k` trains on the new `megatron-2d1fa8d-fla06` image, which is `megatron-2d1fa8d` with flash-linear-attention 0.6.0 instead of 0.4.2. Losses are unchanged, and steps take the same time or slightly less. The other Megatron configs and the Megatron default stay on `megatron-2d1fa8d`.

### Fixed

- Large sampling responses carry the served LoRA weight version in HTTP headers. Stability capture still records oversized responses and skips aborted generations.

- Named sampling checkpoints persist their metadata only on the configured bulletin volume, rather than duplicating it in the artifacts Dict. A fresh deployment using that volume can open their Tinker paths without the original artifacts Dict or trainer session.
- Megatron full fine-tuning and Miles trainers return the same log-probs for repeated forwards of a packed batch on B200 and B300. A Triton miscompile in a flash-linear-attention kernel made them differ by up to 0.3 in probability. Existing deployments pick up the fix with `spindle deploy --refresh-trainer <config>`.
- DeepSeek-V4.1-Flash DSPARK samplers no longer fail when a prompt-scoring request shares a speculative verify batch with a sampling request.

## 0.1.9 - 2026-11-19

New LoRA recipes train Kimi K3, Beam 501B-A23B, GLM-5.3 Flash at 256K context and DeepSeek-V4.1-Flash-1017 at 64K context. Miles LoRA training states now restore after a trainer image update that keeps the same checkpoint format, and removing a config stops its sampler pools.

### Added

- A two-node Qwen3.8-27B DAPO-Math reference definition uses the shared Tinker workload.
- DAPO-Math references validate checkpoint restoration by replaying an Adam momentum step and sampling the restored adapter after the measured workload.
- `glm53-flash-lora-256k`: GLM-5.3 Flash LoRA with 256K-token context on one 8×B300 node, with expert-routing replay. It trains on a new image, `miles-v0.1.2-99e1ebe-kpool-glm53`, which changes GLM's sparse-attention indexer so 256K sequences fit in GPU memory.
- `deepseek-v41-flash-1017-lora-64k`: DeepSeek-V4.1-Flash-1017 LoRA with 64K context. Like `deepseek-v41-flash-lora-64k`, it trains on B300 or B200.
- `kimi-k3-lora-32k` trains LoRA adapters on Moonshot AI Kimi K3 from the MXFP4 release weights, with a 2-node B300 trainer and a 1-node B300 sampler. Adapters train attention, the dense first layer and the shared experts; routed experts stay frozen.
- `beam-501b-a23b-lora-5k` trains `reflection/Beam-1.0-501B-A23B` with BF16 LoRA on two eight-H200 trainer nodes and samples on one eight-B300 node. Attention and MLP gates are separate LoRA targets, and training uses routing replay. It trains on `miles-v0.2.0-8c5de26` and samples on the new `sglang-v0.5.23-568ab74` image, which serves Beam LoRA including its attention output gate. Its trainers use local compiler caches, like `qwen38-27b-lora-256k`.
- The reference-run catalog has a Beam definition, `beam_blog_repro.toml`, that trains on DAPO-Math and evaluates on AIME25 to reproduce the published Beam LoRA run. The index holds an earlier 42-update execution and the published curve.
- Every reference-run output follows one format, validated by `reference_runs/catalog.py` and described in `reference_runs/README.md`. Index entries for executions outside Spindle record `source` instead of Spindle provenance.

### Changed

- `qwen35-9b-instruct-lora-16k` trains on one B200 instead of eight H100s, and samples on B200 only, with the `modal-labs/Qwen3.5-9B-DFlash` drafter. It no longer falls back to H200 samplers. Older checkpoints also need the old eight-H100 layout; see "Older Qwen3.5-9B instruct 16K checkpoints" in docs/deployment-configs.md.
- `qwen38-27b-lora-256k` uses `miles-v0.2.0-8c5de26` and local trainer compiler caches to avoid corrupt generated modules observed with shared caches. Checkpoints saved with the previous `miles-v0.1.1-52a7a99` default cannot restore with the new image. Set `trainer_image` back to `miles-v0.1.1-52a7a99` to restore those checkpoints.
- Miles LoRA checkpoints restore on a trainer running a different Miles commit, as long as the checkpoint format, adapter layout, base model and LoRA settings match. Before, any commit change rejected the restore, so moving a config to a newer image stranded its saved training states. Training states saved with 0.1.7 or earlier now restore on the current v0.1.x images without setting `trainer_image`. Checkpoints saved on `miles-v0.1.x` images still don't restore on `miles-v0.2.0` images, which use a different checkpoint format.
- A checkpoint that a Miles v0.2.0 trainer refuses to load, for example because its expert adapters don't match, now fails only that request. Before, it stopped the trainer and every model on it.
- DeepSeek-V4.1-Flash samplers run SGLang v0.5.23 like every other sampler, with decoder SWA bounded replay turned off. On v0.5.23 that feature made LoRA samplers crash on long prompts, and its logprobs don't match a full prefill. The samplers switch over at their next deploy (#304).

### Fixed

- `qwen35-9b-lora-64k` and `qwen35-9b-lora-128k` start again. They split the model across four GPUs (tensor parallel size 4) instead of eight, because the Miles native adapters they use since 0.1.8 reject eight for Qwen3.5-9B. `qwen35-9b-lora-128k` and the shared-server recipe built on it train on four B200s instead of eight H200s.
- Removing a config with `spindle remove` or `DELETE /api/v1/spindle/deployments/{name}` also stops its LoRA and full fine-tuning sampler pools. Before, they kept running, and billing for warm replicas, until stopped by hand.
- Miles v0.2.0 trainers can gather checkpoint and sampler captures across nodes without racing checkpoint persistence.
- Reference plots leave gaps for missing measurements instead of joining timing points across a restart.
- Long-sequence training requests with expert-routing replay no longer fail with intermittent 503 errors.

## 0.1.8 - 2026-11-18

Qwen3.5 LoRA recipes now train the linear-attention layers, and the dense Qwen and Nemotron-3 Nano LoRA recipes move to Miles native adapters, so checkpoints they saved before 0.1.8 load only on their original trainer image. A new recipe trains Nemotron 3.5 Super VL 120B-A12B on text, sampled logprobs match the trainer at any temperature, multi-target scoring handles mixed candidate counts in one pass, and a rewritten guide shows how to profile and tune a deployment config.

### Added

- Miles LoRA clients accept the stock Tinker SDK’s `create_lora_training_client(seed=...)` to reproduce adapter initialization without changing other clients’ random streams.
- `nemotron35-super-vl-120b-a12b-lora-64k` trains LoRA adapters on NVIDIA Nemotron 3.5 Super VL 120B-A12B. Training and sampling take text only: image inputs are not accepted, and adapters apply to the language model.
- Sampling supports the Tinker SDK's `prompt_logprobs_last_n`. It returns prompt logprobs for only the last N prompt tokens, so the rest of the prompt can come from the prefix cache.
- Pretrained DFlash inference recipes for Qwen3-8B, Qwen3.5-9B, Qwen3.8-27B and GLM-5.3 Flash, plus Qwen3.5-4B native MTP using its cached target checkpoint.
- An opt-in `miles-v0.2.0` trainer image with native adapter checkpoints, for single-node trainers in bridge mode. It trains the same shared-`lora_A` adapter layout as the existing images, which remain the default. Checkpoints don't restore across Miles versions. See [Images](docs/deployment-configs.md#images).
- `spindle usage --group-by` takes several label keys separated by commas, such as `team_id,run_id`, and prints one column per key.
- `megatron_cfg.logprob_chunk_tokens` makes full fine-tuning trainers score log-probs that many tokens at a time, so memory no longer grows with row length. It needs tensor and pipeline parallel size 1.
- Reference runs automatically index successful executions under `reference_runs/outputs/`, recording server-reported Spindle commit and version. Process locks protect run IDs, output paths and index updates; scratch outputs remain uncatalogued.

### Changed

- The Qwen3.5-2B, Qwen3.5-4B and Qwen3.5-9B-Base LoRA recipes now also train the linear-attention layers, which make up three of every four layers. Checkpoints these recipes saved before this change can't be loaded into them. To keep using one, load it into a variant with the old targets, as described in [Older Qwen3.5 LoRA checkpoints](docs/deployment-configs.md#older-qwen35-lora-checkpoints).
- Single-node dense Qwen2.5, Qwen3, Qwen3.5, Qwen3.8 and Nemotron-3 Nano LoRA recipes use Miles native canonical adapters with independent projection factors and a sampler image supporting canonical GDN targets. Nano uses FP32 expert reductions and deterministic kernels so repeated scores and optimizer replay agree. Older checkpoints require their original trainer image and adapter layout.
- Miles multi-target scoring shares one vocabulary softmax across mixed candidate counts in supported scoring modes, preserving each datum's output shape and batch order.
- [Profiling](docs/profiling.md) now walks from measuring a step to choosing which config fields to change, for trainers and samplers.
- Reference runs use flat TOML definitions, a typed execution index, and flat JSONL outputs. A shared launcher selects the exact deployment for the existing DAPO-Math workload.
- The reference launcher accepts workload arguments only through the TOML definition's `script_args`; extra command-line arguments are rejected.
- Reference deployment overrides use explicit typed fields and reject undeclared settings.
- Indexed reference runs require a TOML definition in `reference_runs/configs/`. Temporary definitions can use scratch output paths.
- DAPO-Math reference definitions must specify a tokenizer model and pinned revision. Direct script callers must pass `--tokenizer MODEL REVISION`.
- The standard 32K LoRA recipes for Qwen3-8B, Qwen3.5-9B Instruct, Qwen3.8-27B and GLM-5.3 Flash use DFlash; Qwen3.5-4B uses native MTP. These replace the separate `with-spec` and `mtp` variants. Qwen3-8B samples on one B300 instead of two H100 GPUs, and Qwen3.5-4B uses B200 for training and sampling.
- `nemotron35-lightning-30b-a3b-lora-64k` trains on two B300s with one model copy per GPU, and samples on B200s with 128 requests per sampler. The previous H200 layout is now `nemotron35-lightning-30b-a3b-lora-64k-h200`; use it when B300s or B200s are not available. The 256K recipe and the shared-server recipe keep H200 trainers and samplers.
- `nemotron35-lightning-30b-a3b-lora-64k` samples on a B200 with the model's multi-token prediction layer, which speeds up decoding. `nemotron35-lightning-30b-a3b-lora-64k-h200` keeps an H200 sampler, which now runs 89 requests at once instead of 128.
- The 64K full fine-tuning recipes split each model across fewer GPUs. Qwen3.5-4B and Qwen3.5-9B train on four B300s or B200s, Qwen3.6-27B on eight B300s, and the 35B-A3B recipes on eight B300s or B200s. Training states saved on the old layouts can't be resumed with `load_state_with_optimizer`, but `load_state` still loads their weights.
- Full fine-tuning trainers compile their linear-attention and attention kernels once instead of on most steps, and split rows evenly across data-parallel GPUs, so steps are faster and steadier.
- MoE LoRA training on the default Miles images gives the expert token permute a scatter-add backward, which is faster than the BF16 index_add it replaces.
- Miles LoRA training builds the logits gradient once per micro-batch instead of once per row. Steps with many short rows run faster and hold less memory; results are unchanged.
- Every bundled config sets its own `trainer_image` and `inference_image`, so SGLang and Miles can be upgraded one config at a time. The images each config runs are unchanged. Configs that leave these fields empty still use the defaults. See [Images](docs/deployment-configs.md#images).
- Image names now include the fork commit, and a named image is never changed in place. The names `miles-v0.1.2` and `miles-v0.2.0` are rejected, so update `trainer_image` in your configs to `miles-v0.1.2-99e1ebe` or `miles-v0.2.0-8c5de26`. The defaults now have names too: `miles-v0.1.1-52a7a99` and `megatron-2d1fa8d` for trainers, and `sglang-v0.5.23-c4182b2` for samplers. The DeepSeek-V4.1 and GLM-5.3 Flash images are now `sglang-v0.5.21-a3e0e17`, `sglang-v0.5.23-c4182b2-glm53` and `miles-v0.1.2-99e1ebe-glm53`.
- Synthetic guess-number regressions select existing cookbook renderers for Qwen2.5-3B/7B-Instruct, Qwen3-4B and Qwen3.5-2B instead of skipping them when cookbook model metadata is missing.

### Removed

- `SPINDLE_EXCLUDE_RESERVED_CAPACITY` is no longer read. Set `platform.modal.exclude_reserved_capacity` in each config instead.

### Fixed

- Qwen3.5 and Qwen3.6 LoRA trainers no longer pause for several seconds when a step brings new row lengths. On a fresh `qwen35-4b-lora-32k` trainer, such steps took 7.5–26 s instead of about 2.5 s.
- Sampled-token logprobs are now the model's temperature-1 logprobs at any sampling temperature, matching what the trainer computes. RL scripts that sample at a temperature other than 1 get correct importance ratios for importance sampling, PPO, CISPO and DRO.
- LoRA trainers for the Nemotron recipes restart the Mamba state at each row packed into a micro-batch. Before, every row after the first started from the previous row's state, so its log-probs and gradients were wrong. The `miles-v0.2.0` image already did this.
- Miles LoRA trainers no longer rescale gradients kept from earlier `forward_backward` calls, including another client's on the same trainer. The `miles-v0.2.0` image already had this fix.
- When a `forward_backward` or `forward` call runs out of GPU memory on a Miles LoRA trainer, the request fails with an out-of-memory error and the trainer keeps serving, with earlier gradients kept. This covers one-GPU trainers and dense models that use only data parallelism. Other layouts still restart the trainer.
- On those trainers, when `forward_backward` requests from several clients run together and one runs out of GPU memory, only that request fails. The others run again one at a time and return their normal results. Before, every request that ran with it failed with the same error and lost its gradients.
- Miles LoRA trainers deployed with `SPINDLE_TORCH_PROFILE_STEP` keep serving requests while the profiled step's trace is written. Before, every client on the trainer waited for the write, which took from half a minute to several minutes. Traces no longer record tensor shapes or memory unless you set `SPINDLE_TORCH_PROFILE_SHAPES=1` or `SPINDLE_TORCH_PROFILE_MEMORY=1`.
- Miles LoRA trainers deployed with `SPINDLE_TORCH_PROFILE_STEP` no longer crash after the profiled step when the client sends the next `forward_backward` while sampler weights are still publishing. The trainer no longer writes `controller.trace.json.gz` or `controller.key_averages.txt`; the per-GPU `rank<N>` traces are unchanged.
- `create_lora_training_client` now fails right away with a 400 when the deployment can't train the requested LoRA: a rank above its maximum, a different `train_attn` or `train_mlp`, or `train_unembed=False` on a deployment that trains the unembedding. The error names the settings to use. Before, it came only after a trainer had started and loaded the model.
- Sampling requests with an option Spindle does not support, such as `prompt_alt_tokens_k` or `topk_sample_logprobs`, now fail right away with a 400 that names the option. Before, the server retried them three times before the client saw an error.
- Built-in Miles v0.2.0 images reject the unvalidated Bridge/canonical adapter combination before starting a trainer.
- Malformed `spindle add` fields such as `--=1` reach recipe validation instead of being parsed as abbreviated top-level options.
- A sample that fails because its sampler can't read the recipe registry is reported as lost, so the Tinker SDK resubmits it instead of ending the run.
- Speculative samplers use a corrected SGLang runtime that honors the earliest matching string, regex or EOS stop within an accepted token block.
- Draft checkpoint revisions use separate cache directories, and downloads sharing target weights run one at a time.
- Trainer backends use a local Unix socket so another process cannot take their port while model weights load and make startup fail.
- Miles LoRA images support seeded adapter initialization under `miles-v0.1.1-52a7a99`, `miles-v0.1.2-99e1ebe`, `miles-v0.1.2-99e1ebe-glm53` and `miles-v0.2.0-8c5de26`. The default Miles image and every bundled Miles config use these. A checkpoint restores only on the Miles revision that saved it. To restore a training state saved with 0.1.7 or earlier, set `trainer_image` to `miles-v0.1.1-fdd808c`, `miles-v0.1.2-f2f8447` for DeepSeek-V4.1, or `miles-v0.1.2-464efc9-glm53` for GLM-5.3 Flash.

## 0.1.7 - 2026-11-15

See what each run or team costs on a shared deployment: Spindle records the tokens every session uses, serves them through Tinker's `get_billing_usage`, and `spindle usage` turns them into dollars per run or label. See [Cost attribution](docs/cost-attribution.md).

### Added

- Token usage per session on shared trainers and samplers, stored on a `<frontend>-usage` Modal Volume and readable with Tinker's `get_billing_usage`. Label runs with `user_metadata`; `SPINDLE_USAGE_LABEL_KEYS` in the frontend's API secret lists the keys kept (default `run_id,team_id`). See [Cost attribution](docs/cost-attribution.md).
- `spindle usage` splits Modal app cost across runs or labels by tokens processed, reading costs from Modal's billing report. Idle and cold-start time of trainers and sampler pools isn't charged to a run but still costs you, so it's shown as separate lines; `--hide-overhead` hides them. If Modal's billing report doesn't cover the whole window yet, only the hours it covers are split.
- `reference_runs/`: a DAPO-Math GRPO workload on the stock Tinker SDK that records learning and timing metrics, with recorded results and a chart script for comparing deployments. Its deployment recipe fixes four H100 trainer GPUs and two single-H100 sampler replicas, and the client records that hardware contract.
- GLM-5.3 Flash LoRA recipes with a model-specific Miles image, including single-node B300 training with RDMA and expert-routing replay.
- `mis`, `score_centered`, and `score_centered_mis` train on recorded sampler supports in Miles LoRA and Megatron full-parameter backends. Replay requires explicit sampling temperature; omitted weights mask prompt positions in both backends.
- `platform.modal.exclude_reserved_capacity`: when `True`, multi-node and RDMA trainers stay off GPUs reserved for the workspace, so the reservation stays free for other jobs. The shared-server example turns it on (#255).

### Changed

- Samplers run SGLang v0.5.23 with PyTorch 2.14.1 and Transformers 5.19. A server's samplers switch over when it is redeployed with a new Spindle version. DeepSeek-V4.1-Flash samplers stay on SGLang v0.5.21, because their LoRA samplers crash on v0.5.23 after loading a trained adapter (#240, #270).
- `inference_target_concurrency` now defaults to `None`, which adds a sampler replica only when every replica holds `sglang_cfg.max_running_requests` requests. New `inference_scaleup_window_s` delays scale-out until load has stayed above the target that long.
- The Qwen3.5-9B 16K and Qwen3.5-4B 32K recipes sample on B200, falling back to H200 (9B) or H100 (4B) when no B200 is free. Batches finish faster; a B200 replica costs more per hour. The 4B sampler also runs 128 requests at once. Qwen3.5-2B and the 9B 64K and 128K recipes stay on Hopper (#254).
- The `spindle deploy` model picker starts with no model selected, so you no longer deploy Qwen3.6-35B-A3B unless you pick it (#281).
- Spindle now requires `tinker>=0.26.0`, the first SDK release whose `SupportedModel` has `trainable` and `sampleable`.
- Replay training prepares expert routes and top-p supports with arrays, reducing CPU work before training.

### Fixed

- A request a Modal-hosted frontend rejected with a 400, such as a misaligned `get_billing_usage` window, no longer makes the Tinker SDK retry it for 5 minutes. Modal's proxy compressed the error and dropped its `Content-Length`, which the SDK treats as a retryable proxy rejection; error responses are now sent uncompressed.
- Local sampling task runners can return an asyncio future as well as a coroutine.
- Retrieving a null or list result returns JSON when the client requests protobuf.
- Frontend containers reread the recipe list as soon as it changes, so a config just added or removed through another container is seen at once by name, by model ID, and in `GET /api/v1/spindle/deployments` and `get_server_capabilities`.
- `spindle stop` no longer aborts on apps that `spindle remove` is already stopping, and removing a config while its apps are still deploying no longer leaves those apps running.
- Sampling requests rejected with HTTP 429 or 503 can retry with the same request ID as soon as capacity is available, instead of replaying the rejection for 30 seconds.
- `get_server_capabilities` now sets `trainable` and `sampleable` on each model, which Tinker SDK 0.26 and later read. Before, both were `null`.
- `spindle remove` and `DELETE /api/v1/spindle/deployments/{name}` now also stop the config's sampler pools. Before, a config with `inference_min_replicas` above 0 kept its warm samplers running after removal.
- Sampling recovers when SGLang loads an adapter but its acknowledgement is lost. A later load error is accepted only when SGLang's registry confirms the same adapter name and checkpoint path.
- Sampling from a `qwen35_35b_a3b_fft_64k` or `qwen36_35b_a3b_fft_64k` full fine-tune no longer runs out of GPU memory while the sampler loads the trained weights (#260).

## 0.1.6 - 2026-11-06

Add and remove configs on a running frontend without redeploying it, wait in line for a trainer slot instead of failing, and see each recipe's training queue.

### Added

- `spindle deploy` registers every recipe in one per-frontend registry instead of baking a configs file into the frontend image, so a deploy adds or updates configs instead of replacing the set; upgrading a pre-registry frontend carries over every recipe it serves (#181).
- `POST /api/v1/spindle/deployments` registers a config on a running frontend and deploys its apps, and `DELETE /api/v1/spindle/deployments/{name}` removes one (#160).
- `spindle add NAME --base BASE --FIELD=VALUE ...` registers a config through that API and waits until its apps are ready; `spindle remove NAME` removes a config while checking whether there are any models still training on it live (#160).
- `qwen25_7b_instruct_lora_32k`: Qwen2.5-7B-Instruct LoRA with 32K context, trained on 4× H100 and sampled on one GPU per replica.
- `qwen25_3b_lora_32k`: Qwen2.5-3B LoRA with 32K context, with one model replica per GPU. The shared server serves both Qwen2.5 recipes (#206).
- `GET /api/v1/spindle/queues` describes each recipe's training queue: waiting clients, free trainer slots, and how many clients were added, placed and released in the last hour (#201, #205).
- `spindle stop` stops a deployment: its frontend, then every trainer, inference, and sampler app it created. Pass the same `--app` and `--env` as the deploy.

### Changed

- Every app a deployment creates now starts with its frontend name, so `spindle deploy --app my-spindle` names its trainers `my-spindle-trainer-<recipe>` and its sampler pools `my-spindle-lora-<recipe>`. Two deployments with different `--app` values can share one Modal environment and recipe names. Deployments without `--app` keep their `spindle-...` names. A deployment made with `--app` on an earlier release gets new worker apps on its next deploy; stop its old `spindle-...` apps with `modal app stop`.
- When every trainer for a recipe is full, creating a model waits for a slot instead of failing with `trainer capacity exhausted`. The Tinker SDK shows the request's place in line. When a slot frees up, the request that has waited longest gets it. Rarely, a brand-new request takes it first.
- Spindle requires Modal 1.6.3 or newer, the first release that builds images with [image builder version](https://modal.com/docs/guide/images#image-builder-updates) 2026.10. Multi-node trainers use `modal.clustered` instead of the deprecated `modal.experimental.clustered`.

### Fixed

- The `qwen35_4b_lora_32k` and `qwen35_2b_lora_32k` trainers no longer run out of GPU memory on batches of many short sequences. They pack up to 16K tokens per GPU instead of 32K; sequences up to the full 32K context still train (#203).
- Full fine-tune training clients and `sample_with_replay` work with Tinker SDK 0.38 (#212).

## 0.1.5 - 2026-11-02

Faster DeepSeek-V4.1-Flash training, 64K and 128K DeepSeek-V4.1-Flash recipes, and frontends that can require a Modal proxy token.

### Added

- `deepseek_v41_flash_lora_64k`: DeepSeek-V4.1-Flash LoRA with 64K context. It trains at TP8 on B300 or B200; H200 cannot hold a 64K training sequence for this model (#178).
- `deepseek_v41_flash_lora_128k`: DeepSeek-V4.1-Flash LoRA with 128K context (#172).
- LoRA trainers can split one long sequence across GPUs for models that need it, such as DeepSeek-V4.1 (Miles `allgather_cp` with `qkv_format: bshd`), including batches that train several LoRA adapters at once (#172).
- `platform.url_label` sets the part of the frontend URL after the double dash, so `"prod"` gives `https://<workspace>-<environment>--prod.modal.run`. `platform.requires_proxy_auth` makes Modal turn away frontend requests without a [proxy token](https://modal.com/docs/guide/webhook-proxy-auth). Deployments that set neither keep their URL and stay reachable by stock Tinker clients (#180).
- `examples/shared-server`: one deployment a team shares, with one LoRA recipe for each bundled base model on a `prod` frontend in its own environment, a smoke test, a script that adds the proxy token to any Tinker script, and a workflow that redeploys it from `main` (#139, #189, #192).
- Every Spindle deployment is tagged with its version, such as `v0.1.5`. The Tag column of each app's deployment history shows which Spindle release it runs (#179).

### Changed

- When a frontend serves several recipes for the same model, requests by model name go to the recipe with the longest context, instead of whichever was deployed first. Pass a recipe's name as `base_model` to pick that recipe. `get_server_capabilities` lists every recipe and its context length. Sampling a saved adapter uses the recipe that trained it (#171).
- Deployments now download base weights for up to four recipes at once, so a small model no longer waits behind a large one (#182).
- The DeepSeek-V4.1-Flash 8K and 32K LoRA trainers now train several sequences together instead of one at a time, so training steps take less time and use more GPU memory. On two 8× H200 nodes, a 32K GRPO training step drops from 128 to 57 seconds. Recipes based on them inherit this; set `miles_cfg.dynamic_batch_size: False` and `miles_cfg.cli_options.qkv_format: "bshd"` to keep the previous behavior (#193).

### Fixed

- Scripts on Tinker SDK 0.36 or newer, including tinker-cookbook, no longer fail with a 404 when they exit. Spindle now accepts the SDK's end-of-session call and frees that session's models right away (#190).
- Creating a model no longer fails with `trainer capacity exhausted` when a trainer finishes starting while the model is being placed (#185).

## 0.1.4 - 2026-10-29

Faster DeepSeek-V4.1-Flash sampling and sampler starts, and agent skills for working with Spindle.

### Added

- `deepseek_v41_flash_lora_32k_b300`: the 32K DeepSeek-V4.1-Flash recipe on B300, which holds a 32K row at TP2 (#163).
- `spindle skills install` installs agent skills that explain deploying Spindle, where it differs from Tinker, and how to run experiments on it (#140).

### Changed

- The DeepSeek-V4.1-Flash 32K recipes train at TP4 instead of TP8 on H200 and B200, so each rank runs half as many micro-batches per step. The 1017 32K recipe inherits this (#163).
- The DeepSeek-V4.1-Flash 32K recipes decode with the checkpoint's draft heads (SGLang's DSpark mode). A long sample that used to finish alone at 30 to 60 tokens per second now finishes several times faster, and samples keep the model's own distribution because the full model checks every draft token. The sampler takes four to seven minutes longer to start, which a 32K run earns back within about five steps. The 8K recipes are unchanged (#165).
- DeepSeek-V4.1-Flash samplers run 128 requests at once instead of 32, so a GRPO step's samples generate together instead of in four waves (#147).
- DeepSeek-V4.1-Flash samplers start sooner: they read the checkpoint with eight threads instead of one (#148), each GPU rank pins its own eighth of the Engram tables instead of all ranks pinning one shared copy, which saves 200 to 250 seconds on 8× H200 (#149), and they keep their compiled kernels on the shared kernel-cache volume, like trainers, which saves about five minutes once the cache is warm (#146, #167). Other recipes can keep SGLang's caches on the volume too by setting `SGLANG_CACHE_DIR` under `/root/.cache/kernel-cache` in `inference_env`.
- Sampler images no longer build SGLang's prompt-indexing extension at startup; it ships prebuilt (#146).
- Every sampler sets `SGLANG_ENABLE_LORA_CSGMV_SPLIT_K=1`. SGLang still applies split-K only to the BF16 rank-32 CSGMV shapes it measured, and never in deterministic mode. LoRA servers already set the flag (#123); set it to `0` in `inference_env` to turn it off. `qwen35_9b_instruct_lora_256k` set the flag under its old name, so split-K never ran there before (#151).

## 0.1.3 - 2026-10-28

Faster training for LoRA classifiers that score several candidate labels per position, and cache-aware routing for LoRA samplers.

### Added

- `qwen3_4b_lora_32k`: Qwen3-4B LoRA on 4× H100 with 32K context, one model replica per GPU (#142).
- Qwen3.8-27B LoRA recipe with B200 samplers, `qwen38_27b_lora_16k_b200`, which serves with the TensorRT-LLM attention backend and 64-token pages (#145).
- LoRA samplers can route each request to the replica with its longest cached prefix with `inference_lora_routing = "cache_wait"`, while keeping request load and pinned KV memory within bounds. The router runs in Rust inside each sampling container. It measures the pool's prefill rate from completed requests unless `inference_routing_prefill_tokens_per_second` sets it, and `inference_routing_balance_absolute`, `inference_routing_balance_relative` and `inference_routing_cache_threshold` tune it. Pools without routable replicas, including pools scaled to zero and pools whose SGLang cache publishes no observations, fall back to Modal's gateway routing (#121, #122, #123).

### Changed

- LoRA recipes use `cache_wait` routing by default when SGLang runs one data-parallel rank, and Modal session affinity otherwise. `inference_lora_routing = "affinity"` keeps session affinity. `inference_routing_balance_absolute` defaults to 40% of `max_running_requests`, and at least 4 (#123).
- LoRA samplers enable SGLang's CSGMV split-K kernel. For rank-32 adapters on models with 4,096-wide hidden layers, such as Qwen3.5-9B and Qwen3-8B, it speeds up the LoRA kernels for decode-sized batches by up to 2.9× on H200 and 2.6× on B200. Set `SGLANG_ENABLE_LORA_CSGMV_SPLIT_K=0` in `inference_env` to disable it (#123).
- The frontend server runs in `platform.modal.region`, or `us-east` when no region is set. Only the CPU frontend is placed; trainers and samplers stay unpinned unless the recipe sets a region. Before, frontend containers could start in any region, and one on another continent added 2 s or more to each training step (#152).
- `forward` requests use the same binary transport and protobuf results as `forward_backward`, and queued forwards are batched into one trainer call (#153).
- The Miles backend prepares labels and weights with numpy instead of per-value Python loops (#154), and passes training rows and log probabilities to its GPU workers as arrays instead of Python lists (#158). Large batches spend less time between the request and the GPU work.
- When every datum in a batch has the same number of candidate labels (`target_tokens` shaped `[sequence_length, K]`), the Miles backend scores all K labels from one softmax over the vocabulary instead of K (#157).

## 0.1.2 - 2026-10-27

DeepSeek-V4.1-Flash LoRA recipes for the original and 1017 releases, loaded from DeepSeek's own weights, and multi-LoRA trainer scheduling for clients that train independently.

### Added

- DeepSeek-V4.1-Flash-1017 LoRA recipes, `deepseek_v41_flash_1017_lora_8k` and `deepseek_v41_flash_1017_lora_32k`, which load the 1017 release (#129).
- DeepSeek-V4.1-Flash LoRA recipe with 32K context, `deepseek_v41_flash_lora_32k`. It splits each layer across eight GPUs instead of four (#128).
- `deepseek_v41_flash_lora_8k` falls back to B200 and H200 for the trainer and samplers (#128).
- `trainer_max_clients_per_batch` caps how many multi-LoRA clients a trainer trains together. With `1`, each client's step runs on its own, so clients that train independently no longer wait for each other (#124).
- Samplers serve SGLang's Prometheus metrics at `/metrics`, so Modal collects inference metrics for sampler deployments (#125).
- Example launchers for the Qwen3.8-27B DAPO run on 4 H200s and 12 B200s (#135) and the Qwen3.5-9B SWE-Gym run on B300s (#136).

### Changed

- DeepSeek-V4.1-Flash recipes load DeepSeek's FP8/FP4 release instead of a BF16 export. The trainer dequantizes it to BF16 as it loads, and samplers serve it with FP8 routed experts. Redeploying downloads the release once (#128).
- `deepseek_v41_flash_lora_8k` keeps one sampler running for the length of a run, so the first sample doesn't wait for the weights to load. Recipes that subclass it inherit this (#134).
- DeepSeek-V4.1-Flash samplers queue up to 128 requests instead of 8, so a GRPO step's group samples no longer get 503s and retries (#141).
- Multi-LoRA trainers run optimizer steps, checkpoint saves and sampler-weight captures ahead of queued `forward_backward` requests, and serve queued training requests oldest first (#124).
- A sampling request delivered again with the same request ID shares the in-flight work or the completed response instead of generating twice (#120).

### Fixed

- DeepSeek-V4.1-Flash trainers on B200 no longer hang in their first step (#128).
- Miles' gloo process group waits as long as `distributed_timeout_minutes`, so trainers on slow-loading hosts no longer time out after 30 minutes (#128).
- The Miles v0.1.2 trainer image, the Miles Megatron base image and the SGLang image are pinned to exact commits or digests, so a cached build cannot serve an older fork branch (#128, #131).
- The rollout image builds SGLang's radix-tree binding from the pinned fork revision, so the scheduler no longer crashes when routing observations are enabled (#137).
- A sampling request that waited longer than 30 seconds, or a future polled after its sample completed, no longer fails with `unknown key family: sampler_warm` (#130).
- Training runs named in sampler paths, `<model_id>:train:0`, resolve to the model's checkpoints, so tinker-cookbook's `run_inspect_evals` finds the base model (#130).

## 0.1.1 - 2026-10-23

The first versioned release. Deployments made before it report `0.1.0`.

### Added

- Spindle reports its version and source commit: `spindle --version`, `spindle_version` and `spindle_commit` (short SHA) tags on every Modal app Spindle creates, and the version and full SHA in `/api/v1/get_server_capabilities`.
- Spindle apps carry `_modal_source`, `spindle_role`, job type, framework and model tags for usage reporting (#99).
- `trainer_gpu` and `inference_gpu` accept a list of GPU types in preference order (#89). `qwen36-35b-a3b-lora-32k` falls back from H200 to B300 and B200.
- `spindle deploy` interactive mode (#91) and a check for required environment variables (#92).
- Support for Tinker SDK 0.25 through 0.33 (#3, #69).
- Multiple target tokens per input position (#104).
- Model recipes with multi-LoRA backend support (#35), a Qwen3.5 9B 256K config (#86), and output-head LoRA for Qwen3.6 35B (#103).
- DeepSeek-V4.1-Flash LoRA recipe, `deepseek_v41_flash_lora_8k`, trained and served on B300s from pinned BF16 weights (#73, #74, #75).
- `trainer_image` selects a named trainer image, and multi-LoRA Miles recipes can run on Miles v0.1.2. LoRA target modules accept wildcard checkpoint paths (#74).
- While a trainer waits for GPU capacity, `create_model` reports which GPUs it is waiting for and for how long, instead of "starting a trainer" (#113).
- Per-phase startup timing on trainer and sampler containers (#58).

### Changed

- **GPU placement is no longer pinned to `us-west` by default** (#4). `platform.modal.region` now defaults to `None`; set it only to restrict placement.
- SGLang v0.5.21 and a newer Stitch (#30).
- gpt-oss presets: train `lm_head` LoRA to match Tinker SDK defaults (#6), serve LoRA from BF16 weights (#7), and retuned trainer and sampler parallelism and admission limits (#36, #40, #45, #49).
- Sampling: multi-turn conversations route to one sampler replica (#46), and warm sampler pools persist between training steps (#37).
- Faster cold starts: TileLang kernels persist in the shared kernel cache (#82), the asset download is skipped once weights are on the volume (#83), and `spindle deploy` builds the sampler image up front (#95).
- `spindle deploy` starts each model's base-weight download in the background. `create_model` and `create_sampling_client` return immediately, report download progress while they wait, and work for checkpoints that take longer than a request timeout to download (#107).
- Deployment configs reach the frontend as a file instead of an environment variable (#94).
- Optimizers other than AdamW are rejected instead of silently running AdamW (#78, #101).
- A client that asks to train the unembedding, as Tinker clients do by default, keeps it frozen when the deployment doesn't target it, instead of being refused (#74).
- Lower request and training overhead (#29, #31, #41, #42).

### Fixed

- `spindle deploy` from macOS and other onboarding issues (#23).
- Miles CLI overrides applied after all argument groups are registered (#5).
- Miles LoRA A initialization matches PEFT and Tinker (#10).
- Grouped-expert LoRA checkpoint loading in the pinned Miles version (#16).
- `execute_sample` is non-preemptible (#15).
- `load_state` on multi-node LoRA trainers, which failed on missing checkpoint shards (#74).
