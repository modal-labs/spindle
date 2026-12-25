# LoRA training with Loom

[Loom](https://github.com/modal-labs/loom) runs the trainer in its own Python 3.13 image. SGLang serves the adapters. Clients use the stock Tinker SDK and need no Loom installation.

## Choose a recipe

Follow the [server setup](../README.md#set-up-the-server), then select Loom in the deployment picker or deploy a named recipe. Existing Miles recipes keep their backends. `spindle deploy --all` skips Loom.

```bash
uv run spindle deploy gpt-oss-20b-lora-32k-loom qwen35-9b-instruct-lora-32k-loom
```

The 32K recipes support 32,768 tokens per document and LoRA ranks from 1 through 32. The microbatch column shows how many tokens the trainer can pack together across documents. The Qwen3.5 0.8B trainer supports eight concurrent adapters and eight parallel sampler exports. It uses two data-parallel replicas. Each GPU packs up to 32,768 tokens per microbatch and processes whole documents. The other 32K trainers support two concurrent adapters.

| Recipe | Base model | Trainer | Microbatch | Per sampler |
| --- | --- | --- | ---: | --- |
| `gpt-oss-20b-lora-32k-loom` | openai/gpt-oss-20b | 2 × B300 | 128K | H200 |
| `gpt-oss-120b-lora-32k-loom` | openai/gpt-oss-120b | 2 × B300 | 128K | H200 |
| `qwen3-4b-lora-32k-loom` | Qwen/Qwen3-4B | B300 | 32K | B200 |
| `qwen3-8b-lora-32k-loom` | Qwen/Qwen3-8B | 2 × B300 | 64K | B200 |
| `qwen35-0-8b-lora-32k-loom` | Qwen/Qwen3.5-0.8B | 2 × B300 | 32K | B200 |
| `qwen35-4b-lora-32k-loom` | Qwen/Qwen3.5-4B | 2 × B300 | 64K | B200 |
| `qwen35-9b-instruct-lora-32k-loom` | Qwen/Qwen3.5-9B | 2 × B300 | 32K | B200 |
| `qwen35-35b-a3b-lora-32k-loom` | Qwen/Qwen3.5-35B-A3B | 2 × B300 | 64K | 2 × B200 |

On B300, GPT-OSS uses MXFP4 for both weights and activations (W4A4) in the routed expert forward pass. Loom uses MXFP8 to compute input gradients for those experts.

GLM-5.4 supports eight concurrent adapters per trainer and publishes one sampler export at a time. The other long-context recipes support four concurrent adapters per trainer and four parallel sampler exports. They allow sampling mask and probability capture for score centering. For unfiltered probability capture use `temperature=1`. The sampler returns the 32 most likely tokens and the sampled token without changing the distribution. For other temperatures use greedy sampling or set `top_k` between 1 and 4096.

| Recipe | Trainer | Microbatch | Per sampler | Max rank | Tinker LoRA settings |
| --- | --- | ---: | --- | --- | --- |
| `glm54-lora-256k-loom` | 8 × B300 | 256K | 8 × B300 | 64 | Defaults |
| `qwen4-35b-a3b-lora-64k-loom` | 2 × B300 | 64K | B300 | 64 | Defaults |
| `qwen4-35b-a3b-lora-256k-loom` | 2 × B300 | 256K | B300 | 64 | Defaults |
| `deepseek-v41-flash-1214-lora-128k-loom` | 4 × B300 | 128K | 4 × B300 | 32 | `train_unembed=False` |
| `deepseek-v41-flash-1214-lora-256k-loom` | 8 × B300 | 256K | 4 × B300 | 32 | `train_unembed=False` |
| `inkling2-small-lora-128k-loom` | 8 × B300 | 128K | 4 × B300 | 32 | `train_mlp=False` |

Pass the settings in the last column to `service.create_lora_training_client`. DeepSeek trains attention and shared experts. Inkling trains attention and the output head. Both leave routed experts frozen.

The [GLM-5.4 recipe](../src/spindle/configs/glm54_lora_256k_loom.py) trains text adapters on the public MXFP8 weights. It trains attention, dense layers and both shared and routed experts by default. The output head stays frozen even when the SDK sends `train_unembed=True`. To train only attention or only the feed-forward layers, set `train_mlp=False` or `train_attn=False`.

GLM-5.4 keeps the optimizer state in host memory. Restoring a rank-64 checkpoint can pause all clients on the trainer for several minutes. The sampler uses deterministic inference, but the trainer and sampler choose experts and sparse attention positions independently. Their log probabilities can differ even before the first update.

If Loom is the only LoRA deployment for a model, you can keep using its Hugging Face ID as `base_model`. Adding a Loom recipe to an existing frontend leaves earlier recipes in place. In that case use the exact recipe name to select Loom. A Hugging Face ID selects the longest context for that training mode.

The tokenizer still uses the Hugging Face ID. Sampler exports and training checkpoints remember the selected deployment. The first GPT-OSS sampler startup can take several minutes to compile the MXFP4 expert kernels.

## Run an RL update

Set `TINKER_BASE_URL` and `TINKER_API_KEY` for your server. This example samples one token per completion, gives even token IDs a reward of one, and subtracts the mean reward. Only the generated token contributes to the policy gradient.

```python
from statistics import mean

import tinker

service = tinker.ServiceClient()
trainer = service.create_lora_training_client(
    base_model="qwen35-9b-instruct-lora-32k-loom", rank=8, seed=10
)
tokenizer = trainer.get_tokenizer()
prompt = tokenizer.encode("A random number from 1 to 9 is", add_special_tokens=False)
inputs = tinker.ModelInput.from_ints(prompt)
sampler = trainer.save_weights_and_get_sampling_client()
samples = sampler.sample(
    prompt=inputs,
    num_samples=12,
    sampling_params=tinker.SamplingParams(max_tokens=1, temperature=1.0),
).result().sequences
rewards = [float(s.tokens[0] % 2 == 0) for s in samples]
if len(set(rewards)) == 1:
    raise RuntimeError("All rewards matched. Sample another group before training.")

data = []
n = len(prompt)
baseline = mean(rewards)
for sample, reward in zip(samples, rewards, strict=True):
    data.append(tinker.Datum(
        model_input=inputs,
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(prompt[1:] + sample.tokens, "int64", [n]),
            "logprobs": tinker.TensorData([0.0] * (n - 1) + sample.logprobs, "float32", [n]),
            "advantages": tinker.TensorData([0.0] * (n - 1) + [reward - baseline], "float32", [n]),
        },
    ))
before = trainer.forward_backward(data, "importance_sampling").result()
step = trainer.optim_step(tinker.AdamParams(learning_rate=3e-4, grad_clip_norm=1.0)).result()
after = trainer.forward(data, "importance_sampling").result()
print(before.metrics["loss:sum"], after.metrics["loss:sum"], step.metrics)
sampler = trainer.save_weights_and_get_sampling_client()
```

Use the new sampler for the next rollout. To resume training, save with `trainer.save_state(name)` and pass the resulting path to `service.create_training_client_from_state_with_optimizer(path)`. A Loom training checkpoint requires the same model revision and LoRA settings. A sampler export contains only the adapter weights and configuration.

Training checkpoints store Hugging Face PEFT weights and Loom optimizer state separately (`hf_peft_lora_v2`). You can resume after increasing `max_lora_rank` or from compatible Miles v0.2.0 distributed checkpoints. For older `hf_peft_lora_v1` checkpoints, load the weights with `service.create_training_client_from_state(path)` to start with a fresh optimizer. The earlier `loom.native.v1` format is no longer supported.

See the [Qwen3.5-9B MATH comparison](lora_validation.md#qwen35-9b-on-math-with-loom-and-miles) for reward curves from Loom, Miles/Megatron and Tinker over 180 training batches.

## Configure a trainer

Start with a [bundled recipe](../src/spindle/configs/qwen35_35b_a3b_lora_32k_loom.py) or set `backend = "loom"` and `parameterization = "lora"` in a [deployment config](deployment-configs.md). Spindle pins the trainer and sampler to the same [checkpoint revision](../src/spindle/backends/loom_config.py).

The Qwen3.5 35B recipe uses two GPUs. They share the work on each document and split the experts and model parameters between them. The three parallelism settings all refer to the same two GPUs. A 64K microbatch can fit two 32K documents or several shorter ones. A 64K microbatch can fit two 32K documents or several shorter ones.

```python
from spindle.configuration import LoomConfig

trainer_gpus_per_node = 2
loom_cfg = LoomConfig(cp=2, ep=2, fsdp=2, microbatch_tokens=65536)
```

- `cp`, `ep` and `fsdp` each default to 1, so each GPU processes whole documents independently. To split each document across all trainer GPUs, set `cp` to `trainer_gpus_per_node`.
- With context parallelism, you can also shard experts with `ep` and parameters with `fsdp`. Both must divide the GPU count.
- `microbatch_tokens` is the token budget per group, including padding. It must fit the longest document. With context parallelism it must be a multiple of twice the group size. Increase it above `max_context_length` to pack more documents together.
- `activation_checkpointing` saves preactivations in MXFP8 by default (`preact_mxfp8`). Use `preact_bf16` to store them in BF16. To save GPU memory, `layer` recomputes whole layers and `layer_offload` also moves layer inputs to host memory.
- `head_chunk_size` limits how many positions the output head scores at once. It defaults to 4096.
- `offload_optimizer_state` sets the fraction of Adam moments stored in host memory, from 0 (the default) to 1. Increasing it frees GPU memory and adds transfers to each update.
- `trainer_max_clients_per_instance` sets the number of adapter slots. `loom_cfg.max_lora_rank` sets the rank limit for both trainer and sampler and defaults to 32. Each Tinker client must enable at least one supported training target.
- Keep checkpoint persistence concurrency at one. A separate process serializes and writes training checkpoints. Increase `sampler_persistence_concurrency` to publish multiple adapters in parallel. After all ranks capture a snapshot, rank zero sends the CPU copy to background workers and batches storage commits. Training can resume after capture. Wait for the save future before consuming the result or stopping the trainer.

Loom accepts cross-entropy, importance sampling, PPO, CISPO, DRO and DPPO. It also supports [score centering and replay](sampler-replay.md) (`mis`, `score_centered`, `score_centered_tis`, `score_centered_mis`) with `sampling_mask` and `sampling_probabilities` stability capture. [Multiple targets per position](multi-lora.md#multiple-target-tokens-per-position) are supported. `routed_experts` capture, multi-node training and full fine-tuning are unavailable on this backend.
