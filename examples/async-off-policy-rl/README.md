# Async off-policy RL

This example trains Qwen3.5-9B with GRPO on competitive programming problems and
compares synchronous training with async training, where sampling and training
run at the same time. It uses the stock
[tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) RL
loop pointed at a Spindle URL. Nothing in the cookbook is patched.

The task is the cookbook's DeepCoder code RL environment. The model writes a
Python solution and may run it once against the problem's unit tests, through a
tool call, before it gives a final answer. The final answer earns a reward of 1
if it passes every test. The tests run in
[Modal Sandboxes](https://modal.com/docs/guide/sandbox). Grading takes real
time, and some problems take much longer than others.

## Why run async

A synchronous GRPO step has two phases. First the sampler generates a batch of
rollouts and the sandboxes grade them. Then the trainer runs one update on that
batch. While the sampler works the trainer is idle, and while the trainer works
the sampler is idle. The first phase also lasts as long as its slowest rollout,
so one problem whose tests time out holds up the whole step.

Async training fixes both. The sampler keeps generating while the trainer
updates the weights, and the trainer takes the first groups that finish instead
of waiting for the slowest. The rollouts it trains on come from the weights one
step before the ones being trained. That is what "one step off-policy" means:
the batch trained at step `n` was mostly sampled with the weights from step
`n - 1`.

## Why the loss still works

The sampler returns each token's log probability under the weights that
sampled it. The `ppo` and `importance_sampling` losses weight each token's
update by how much more or less likely the trained weights make that token,
which corrects for the gap. `ppo` also clips that ratio, so stale tokens can't
drive a large update.

## Choosing how far off-policy to go

The cookbook sets this with `AsyncConfig.sampling_steps_ahead`. Cookbook
versions before v0.7.0 call it `max_steps_off_policy`. Later versions still
accept that name and log a deprecation warning.

- Leave `async_config` unset for on-policy training. This is the safe default,
  and the right choice when training is a small part of each step and every
  rollout takes about the same time, because overlapping then saves little.
- `StreamMinibatchConfig` is a middle ground that stays on-policy. The trainer
  starts on each minibatch as soon as its groups finish, but the update still
  waits for the slowest rollout, and the next batch waits for the update.
- `sampling_steps_ahead=1` overlaps sampling with training and keeps most data
  one step old. Use it when sampling and training take similar time, or when a
  few slow rollouts hold up each batch.
- Larger values hide long, uneven rollouts such as multi-turn agents. The data
  gets staler, so use a clipped loss such as `ppo` and watch the metrics below.

With `async_config` set, the cookbook trains with `AsyncConfig.loss_fn`, not
`Config.loss_fn`. Its default, `stable_reinforce`, doesn't run on Spindle, so
set `loss_fn="ppo"` on `AsyncConfig` as `train.py` does.

Spindle also doesn't support inflight weight updates, where a running rollout
switches to new weights partway through. `train.py` turns them off with
`inflight_weight_updates=False`, so each rollout samples from one set of
weights.

## Run it

Install the pinned cookbook and log in to Modal, so the sandboxes can start:

```bash
pip install "tinker-cookbook[modal,wandb] @ git+https://github.com/thinking-machines-lab/tinker-cookbook.git@68d1dbfd326b49cab4fa8332872347f4df4d0bd1"
modal setup
export TINKER_BASE_URL=<your Spindle URL>
export TINKER_API_KEY=...
```

Then run each mode:

```bash
export MODAL_POOL_SIZE=64
python examples/async-off-policy-rl/train.py base_url=$TINKER_BASE_URL \
    mode=sync log_path=runs/sync wandb_project=async-off-policy-rl
python examples/async-off-policy-rl/train.py base_url=$TINKER_BASE_URL \
    mode=async sampling_steps_ahead=1 log_path=runs/async wandb_project=async-off-policy-rl
python examples/async-off-policy-rl/train.py base_url=$TINKER_BASE_URL \
    mode=stream log_path=runs/stream wandb_project=async-off-policy-rl
```

If your server requires Modal proxy auth, run the script through
[`with_proxy_auth.py`](../shared-server/with_proxy_auth.py).

Every mode uses 16 problems per step, 8 samples per problem, up to 4,096 new
tokens per turn with thinking turned off, LoRA rank 32, and the `ppo` loss.
`MODAL_POOL_SIZE` sets how many grading sandboxes run at once. The cookbook
default is 32.

## What to watch

- Wall time per step. In async mode the cookbook's `time/total` covers only the
  train step, not the wait for rollouts, so compare runs by elapsed time in
  W&B instead.
- `env/all/reward/total` is the mean reward. It should rise in every mode at a
  similar rate per step.
- `async/staleness_mean` and `async/staleness_max` show how many steps old the
  trained data was. With `sampling_steps_ahead=1` the mean should sit near 1.
  A slow rollout can still be trained several steps later.
- `optim/kl_sample_train_v1` and `optim/kl_sample_train_v2` estimate the gap
  between the sampler's log probabilities and the trainer's. If they climb as
  you raise `sampling_steps_ahead`, the data is too stale.

## Results

We ran each mode for 25 steps on Qwen3.5-9B against a Spindle server, with the
settings above. Times are wall time for steps 1 to 24, leaving out step 0,
which includes startup.

| Mode | Median seconds per step | Mean seconds per step | Total minutes | Mean reward, steps 0-4 | Mean reward, steps 20-24 |
| --- | --- | --- | --- | --- | --- |
| sync | 83 | 121 | 48 | 0.22 | 0.34 |
| stream | 80 | 112 | 45 | 0.22 | 0.35 |
| async, `sampling_steps_ahead=1` | 59 | 59 | 24 | 0.21 | 0.31 |

In sync mode, sampling and grading took about 65 seconds of a typical step and
training about 12. Two sync steps took 6 and 10 minutes because one rollout's
grading did. Streaming minibatches saved only a few seconds, because training
was already short and the update still waited for slow rollouts. Async mode hid
both the training time and those slow rollouts, so its mean step time is half
of sync's.

Reward rose at about the same rate per step in every mode. Staleness averaged
0.96 steps. Most steps trained nothing older than 2 steps, but one slow group
was trained 11 steps after it was sampled. The cookbook trains late groups
rather than dropping them, and the `ppo` clip limits how far they can move the
weights. `optim/kl_sample_train_v1` stayed near 0.0004 in every mode.
