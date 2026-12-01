"""Token-level GRPO loss with response masking."""

TASK = {
    "title": "GRPO Token-Level Clipped Loss with Response Mask",
    "title_zh": "GRPO 逐 Token 裁剪损失（含 Response Mask）",
    "difficulty": "Hard",
    "description_en": """Implement the token-level GRPO clipped policy loss with a response mask.

`grpo_loss` and `grpo_clipped_loss` work on one log-probability per response. A real training step does not: log-probabilities are `(B, T)`, every response token gets its own importance ratio, padded tokens must be excluded, and the batch loss aggregates over real tokens. This is the shape a post-training interview usually asks for.

**Signature:** `grpo_token_loss(new_logps, old_logps, rewards, group_ids, response_mask, clip_ratio=0.2, eps=1e-6, length_norm=True) -> Tensor`

**Parameters:**
- `new_logps` — current policy per-token log-probabilities, `(B, T)`, requires grad
- `old_logps` — rollout-policy per-token log-probabilities, `(B, T)`, treated as constant
- `rewards` — scalar outcome reward per response, `(B,)`, treated as constant
- `group_ids` — integer prompt/group id per response, `(B,)`; every group holds at least 2 responses
- `response_mask` — `(B, T)`, nonzero marks a real response token; padding and prompt tokens are 0
- `clip_ratio` — PPO clip range `epsilon`
- `eps` — stability term added to the group std
- `length_norm` — `True` (default) aggregates the original way, as in the GRPO paper; `False` uses the token-mean variant that verl defaults to

**Returns:** scalar loss

**Constraints:**
- Per-group advantage `A_g = (reward_i - mean_g) / (std_g + eps)` computed over `rewards`, with `std_g` the `torch.std` **default** — the `unbiased=True` sample std over `n-1`. verl and TRL both use that default; switching to the population std rescales every advantage by `sqrt(n/(n-1))`
- The advantage is a per-response scalar broadcast along the token axis and detached
- Ratio is per token: `ratio_bt = exp(new_logps_bt - old_logps_bt.detach())`, elementwise — never a sum over `T`
- Per-token objective: `min(ratio_bt * A, clamp(ratio_bt, 1-clip_ratio, 1+clip_ratio) * A)`
- `length_norm=True` — the original GRPO objective: mean the objective over each response's own tokens, then mean over the responses: `-(1/N) * sum_i (1/|o_i|) * sum_t objective_it`, where `|o_i|` is `response_mask.sum(-1)` and `N` counts only responses with at least one real token. This is what TRL does and what verl calls `seq-mean-token-mean`
- `length_norm=False` — token-mean: `-(objective * mask).sum() / mask.sum()`, i.e. one weight per token. This is verl's default (`loss_agg_mode="token-mean"`) and the Dr.GRPO convention that drops the length normalization to remove the length bias
- The two aggregations are identical on equal-length batches and differ only on ragged ones — implement both, do not hard-code one
- Gradients flow through `new_logps` only
- An all-zero mask must return `new_logps.sum() * 0` — a zero that is still connected to the graph, not a Python float and not NaN

**Not covered here, but worth knowing for the real thing:** a group shrinking to a single response (async rollouts drop samples; verl falls back to `mean=0, std=1` so the advantage is the raw reward instead of NaN), clamping the log-ratio to about `[-20, 20]` before `exp`, dual-clip for negative advantages (a PPO improvement, not part of GRPO), a reference-policy KL term, entropy bonus, and consistent temperature between rollout and training log-probabilities.""",
    "description_zh": """实现带 response mask 的逐 token GRPO 裁剪损失。

`grpo_loss` 和 `grpo_clipped_loss` 是"一条回复一个 log-prob"。真实训练不是这样：log-prob 是 `(B, T)`，每个回复 token 各有自己的重要性比率，padding 必须排除，batch loss 要在真实 token 上聚合。这也是后训练算法岗面试通常要的形态。

**签名:** `grpo_token_loss(new_logps, old_logps, rewards, group_ids, response_mask, clip_ratio=0.2, eps=1e-6, length_norm=True) -> Tensor`

**参数:**
- `new_logps` — 当前策略逐 token 对数概率，`(B, T)`，需要梯度
- `old_logps` — rollout 策略逐 token 对数概率，`(B, T)`，视为常量
- `rewards` — 每条回复一个标量结果奖励，`(B,)`，视为常量
- `group_ids` — 每条回复所属提示/组的整数 id，`(B,)`；每组至少 2 条回复
- `response_mask` — `(B, T)`，非零表示真实回复 token；padding 与 prompt token 为 0
- `clip_ratio` — PPO 裁剪范围 `epsilon`
- `eps` — 加在组内标准差上的数值稳定项
- `length_norm` — `True`（默认）按原始 GRPO 的方式聚合；`False` 用 verl 默认的 token-mean

**返回:** 标量损失

**约束:**
- 组内优势 `A_g = (reward_i - mean_g) / (std_g + eps)` 在 `rewards` 上计算，其中 `std_g` 用 `torch.std` 的**默认**口径——`unbiased=True`，即 `n-1` 的样本标准差。verl 与 TRL 都用的这个默认；换成总体标准差会把所有优势放大/缩小 `sqrt(n/(n-1))` 倍
- 优势是按回复的标量，沿 token 轴广播，且必须 detach
- 比率是逐 token 的：`ratio_bt = exp(new_logps_bt - old_logps_bt.detach())`，逐元素——不是对 `T` 求和
- 逐 token 目标：`min(ratio_bt * A, clamp(ratio_bt, 1-clip_ratio, 1+clip_ratio) * A)`
- `length_norm=True` — **原始 GRPO 口径**：先对每条回复自身的 token 取平均，再对回复取平均：`-(1/N) * Σ_i (1/|o_i|) * Σ_t objective_it`，其中 `|o_i| = response_mask.sum(-1)`，`N` 只统计至少有一个真实 token 的回复。TRL 就是这个写法，verl 里叫 `seq-mean-token-mean`
- `length_norm=False` — token-mean：`-(objective * mask).sum() / mask.sum()`，每个 token 等权。这是 verl 默认（`loss_agg_mode="token-mean"`），也是 Dr.GRPO 去掉长度归一化后的口径
- 两种聚合在**等长 batch 上完全相同**，只有长度不齐时才分叉——两种都要实现，不能写死一种
- 梯度仅通过 `new_logps` 流动
- mask 全零时必须返回 `new_logps.sum() * 0`——仍是连着计算图的 0，不能是 Python float，也不能是 NaN

**本题不考但真实实现里有：** 组内样本被砍到只剩 1 条（异步 rollout 丢样本；verl 退回 `mean=0, std=1`，优势=原始 reward 而不是 NaN）、clip 前的 log-ratio 截断（约 `[-20, 20]`）、负优势的 dual-clip（PPO 的改进，不属于 GRPO）、reference 策略 KL 项、熵奖励，以及 rollout 与训练侧 log-prob 的温度/引擎一致性。""",
    "function_name": "grpo_token_loss",
    "hint": (
        "1. group mean/std over rewards (std = torch.std default), adv = (r - mean) / (std + eps); detach and unsqueeze to (B, 1)\n"
        "2. ratio = exp(new_logps - old_logps.detach())  -> (B, T), elementwise\n"
        "3. objective = minimum(ratio * adv, clamp(ratio, 1-clip_ratio, 1+clip_ratio) * adv)\n"
        "4. length_norm=True: per-response token mean -> mean over responses that have at least one real token\n"
        "5. length_norm=False: -(objective * mask).sum() / mask.sum(); an empty mask returns new_logps.sum() * 0 in both modes"
    ),
    "hint_zh": "1. 在 rewards 上按 group 求 mean/std（std 用 torch.std 默认口径），adv = (r - mean) / (std + eps)；detach 后 unsqueeze 到 (B, 1)\n2. ratio = exp(new_logps - old_logps.detach()) → (B, T)，逐元素\n3. objective = minimum(ratio * adv, clamp(ratio, 1-clip_ratio, 1+clip_ratio) * adv)\n4. length_norm=True：先按每条回复做 token 平均，再对至少有一个真实 token 的回复取平均\n5. length_norm=False：-(objective * mask).sum() / mask.sum()；两种模式下空 mask 都返回 new_logps.sum() * 0",
    "tests": [
        {
            "name": "Basic shape, scalar and graph connection",
            "code": """
import torch
from torch import Tensor
new_logps = torch.randn(4, 5, requires_grad=True)
old_logps = torch.randn(4, 5)
rewards = torch.tensor([1.0, 0.0, 0.5, 0.5])
group_ids = torch.tensor([0, 0, 1, 1])
response_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0],
                              [1, 1, 1, 1, 0], [1, 0, 0, 0, 0]], dtype=torch.float32)
loss = {fn}(new_logps, old_logps, rewards, group_ids, response_mask)
assert isinstance(loss, Tensor) and loss.dim() == 0, 'Loss must be a scalar Tensor'
assert loss.requires_grad, 'Loss must stay connected to new_logps'
""",
        },
        {
            "name": "Numeric check in the original (length-normalized) mode",
            "code": """
import torch
from torch import Tensor

def reference(new_logps: Tensor, old_logps: Tensor, rewards: Tensor, group_ids: Tensor,
              response_mask: Tensor, clip_ratio: float = 0.2, eps: float = 1e-6) -> Tensor:
    advantages = torch.empty_like(rewards)
    for gid in group_ids.unique():
        group = group_ids == gid
        r = rewards[group]
        if r.numel() > 1:
            mean, std = r.mean(), r.std()
        else:
            mean, std = torch.zeros(()), torch.ones(())
        advantages[group] = (r - mean) / (std + eps)
    adv = advantages.detach().unsqueeze(-1)
    ratio = torch.exp(new_logps - old_logps.detach())
    objective = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * adv)
    mask = response_mask.to(objective.dtype)
    lengths = mask.sum(-1)
    valid = lengths > 0
    per_response = (objective * mask).sum(-1)[valid] / lengths[valid]
    return -per_response.mean()

new_logps = torch.tensor([[0.10, -0.20, -0.30, 0.40, 9.0],
                          [-0.50, 0.20, 0.00, 0.00, 9.0],
                          [0.30, 0.30, -0.10, 0.00, 9.0],
                          [-0.10, 0.00, 0.00, 0.00, 9.0]])
old_logps = torch.tensor([[0.00, -0.30, -0.50, 0.20, -9.0],
                          [-0.40, 0.10, 0.00, 0.00, -9.0],
                          [0.00, 0.40, -0.30, 0.00, -9.0],
                          [0.10, 0.00, 0.00, 0.00, -9.0]])
rewards = torch.tensor([1.0, 0.0, 2.0, 3.0])
group_ids = torch.tensor([0, 0, 1, 1])
response_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0],
                              [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.float32)
loss_student = {fn}(new_logps, old_logps, rewards, group_ids, response_mask)
loss_ref = reference(new_logps, old_logps, rewards, group_ids, response_mask)
assert torch.allclose(loss_student, loss_ref, atol=1e-5, rtol=1e-5), 'Default mode must match the length-normalized reference'
""",
        },
        {
            "name": "Numeric check in the token-mean mode",
            "code": """
import torch

new_logps = torch.tensor([[0.10, -0.20, -0.30, 0.40, 9.0],
                          [-0.50, 0.20, 0.00, 0.00, 9.0],
                          [0.30, 0.30, -0.10, 0.00, 9.0],
                          [-0.10, 0.00, 0.00, 0.00, 9.0]])
old_logps = torch.tensor([[0.00, -0.30, -0.50, 0.20, -9.0],
                          [-0.40, 0.10, 0.00, 0.00, -9.0],
                          [0.00, 0.40, -0.30, 0.00, -9.0],
                          [0.10, 0.00, 0.00, 0.00, -9.0]])
rewards = torch.tensor([1.0, 0.0, 2.0, 3.0])
group_ids = torch.tensor([0, 0, 1, 1])
response_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0],
                              [1, 1, 1, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.float32)

loss_seq = {fn}(new_logps, old_logps, rewards, group_ids, response_mask)
loss_tok = {fn}(new_logps, old_logps, rewards, group_ids, response_mask, length_norm=False)

# Recompute the token-mean branch by hand from the same per-token objective.
advantages = torch.empty_like(rewards)
for gid in group_ids.unique():
    group = group_ids == gid
    r = rewards[group]
    advantages[group] = (r - r.mean()) / (r.std() + 1e-6)
adv = advantages.detach().unsqueeze(-1)
ratio = torch.exp(new_logps - old_logps)
objective = torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
mask = response_mask.to(objective.dtype)
expected_tok = -(objective * mask).sum() / mask.sum()

assert torch.allclose(loss_tok, expected_tok, atol=1e-5), 'length_norm=False must use one weight per token'
assert abs(loss_seq.item() - loss_tok.item()) > 1e-4, 'Ragged masks must give different values in the two modes'
""",
        },
        {
            "name": "Padding cannot change the loss or receive gradient",
            "code": """
import torch
new_real = torch.tensor([[0.10, -0.20, -0.30], [-0.50, 0.20, 0.00],
                         [0.30, 0.30, -0.10], [-0.10, 0.00, 0.00]])
old_real = torch.tensor([[0.00, -0.30, -0.50], [-0.40, 0.10, 0.00],
                         [0.00, 0.40, -0.30], [0.10, 0.00, 0.00]])
rewards = torch.tensor([1.0, 0.0, 2.0, 3.0])
group_ids = torch.tensor([0, 0, 1, 1])
mask_short = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.float32)

pad_new = torch.full((4, 2), 5.0)
pad_old = torch.full((4, 2), -5.0)
mask_long = torch.zeros(4, 5)
mask_long[:, :3] = mask_short

for mode in (True, False):
    short = new_real.clone().requires_grad_(True)
    long_logps = torch.cat([new_real, pad_new], dim=1).requires_grad_(True)
    loss_short = {fn}(short, old_real, rewards, group_ids, mask_short, length_norm=mode)
    loss_long = {fn}(long_logps, torch.cat([old_real, pad_old], dim=1), rewards, group_ids,
                     mask_long, length_norm=mode)
    assert torch.allclose(loss_short, loss_long, atol=1e-6), 'Padded tokens must not enter the aggregation'
    loss_long.backward()
    assert torch.all(long_logps.grad[:, 3:] == 0), 'Padded tokens must receive no gradient'
""",
        },
        {
            "name": "Empty mask returns a connected zero",
            "code": """
import torch
new_logps = torch.randn(4, 3, requires_grad=True)
old_logps = torch.randn(4, 3)
rewards = torch.tensor([1.0, 0.0, 2.0, 3.0])
group_ids = torch.tensor([0, 0, 1, 1])
mask = torch.zeros(4, 3)
for mode in (True, False):
    loss = {fn}(new_logps, old_logps, rewards, group_ids, mask, length_norm=mode)
    assert isinstance(loss, torch.Tensor), 'Empty mask must still return a Tensor'
    assert loss.detach().item() == 0.0, 'Empty mask must give a zero loss'
    assert loss.requires_grad, 'The zero must stay connected to new_logps, not be a Python float'
loss.backward()
assert torch.all(new_logps.grad == 0), 'Empty mask must produce zero (not NaN) gradients'
""",
        },
        {
            "name": "Fully masked response is dropped from the response mean",
            "code": """
import torch
new_logps = torch.tensor([[0.1, -0.2], [-0.3, 0.4], [0.2, 0.1], [0.5, -0.1]])
old_logps = torch.tensor([[0.0, -0.1], [-0.2, 0.3], [0.1, 0.0], [0.4, -0.2]])
rewards = torch.tensor([1.0, 0.0, 2.0, 3.0])
group_ids = torch.tensor([0, 0, 1, 1])
mask = torch.tensor([[1, 1], [1, 0], [1, 0], [0, 0]], dtype=torch.float32)

loss = {fn}(new_logps, old_logps, rewards, group_ids, mask)

# Reference: advantages use every reward in the group, the mean only counts responses with real tokens.
advantages = torch.empty_like(rewards)
for gid in group_ids.unique():
    group = group_ids == gid
    r = rewards[group]
    advantages[group] = (r - r.mean()) / (r.std() + 1e-6)
adv = advantages.detach().unsqueeze(-1)
ratio = torch.exp(new_logps - old_logps)
objective = torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
lengths = mask.sum(-1)
valid = lengths > 0
expected = -((objective * mask).sum(-1)[valid] / lengths[valid]).mean()
diluted = -((objective * mask).sum(-1) / lengths.clamp(min=1.0)).mean()

assert torch.allclose(loss, expected, atol=1e-5), 'The response mean must skip responses with no real token'
assert abs(loss.item() - diluted.item()) > 1e-5, 'A fully masked response must not be counted as a zero in the denominator'
""",
        },
        {
            "name": "Clipping only removes gradient outside the trust region",
            "code": """
import torch, math
old_logps = torch.zeros(4, 1)
new_logps = torch.tensor([[math.log(2.0)], [0.0], [0.0], [0.0]], requires_grad=True)
rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
group_ids = torch.tensor([0, 0, 1, 1])
mask = torch.ones(4, 1)
{fn}(new_logps, old_logps, rewards, group_ids, mask, clip_ratio=0.2).backward()
# Row 0 has a positive advantage and ratio 2.0, outside [0.8, 1.2] -> clipped branch is flat.
assert abs(new_logps.grad[0, 0].item()) < 1e-7, 'Ratio outside the clip range must stop the gradient'
# Row 2 has a positive advantage and ratio 1.0, inside the range -> unclipped branch carries gradient.
assert abs(new_logps.grad[2, 0].item()) > 1e-6, 'Ratio inside the clip range must still update the policy'
""",
        },
        {
            "name": "Gradients flow through new_logps only",
            "code": """
import torch
new_logps = torch.randn(4, 3, requires_grad=True)
old_logps = torch.randn(4, 3, requires_grad=True)
rewards = torch.tensor([1.0, 0.0, 2.0, 3.0], requires_grad=True)
group_ids = torch.tensor([0, 0, 1, 1])
mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.float32)
loss = {fn}(new_logps, old_logps, rewards, group_ids, mask)
loss.backward()
assert new_logps.grad is not None and torch.isfinite(new_logps.grad).all(), 'new_logps must receive a finite gradient'
assert old_logps.grad is None, 'old_logps is a constant'
assert rewards.grad is None, 'rewards are advantages, not a differentiable input'
""",
        },
    ],
    "solution": '''def grpo_token_loss(new_logps: Tensor, old_logps: Tensor, rewards: Tensor,
                    group_ids: Tensor, response_mask: Tensor,
                    clip_ratio: float = 0.2, eps: float = 1e-6,
                    length_norm: bool = True) -> Tensor:
    """Token-level GRPO clipped policy loss.

    new_logps: (B, T) current policy per-token log-probabilities
    old_logps: (B, T) rollout-policy per-token log-probabilities, constant
    rewards: (B,) scalar outcome reward per response
    group_ids: (B,) integer group ids; same id means same prompt
    response_mask: (B, T) nonzero on real response tokens
    length_norm: True -> original GRPO (per-response token mean, then response mean)
                 False -> token-mean (verl's default, Dr.GRPO convention)
    returns: scalar loss
    """
    # Per-group advantage, normalized by the sample std (torch.std default, as in verl/TRL).
    advantages = torch.empty_like(rewards)
    for gid in group_ids.unique():
        group = group_ids == gid
        r = rewards[group]
        # Groups carry n >= 2 responses here. In production a group can shrink to one
        # (async rollouts dropping a sample); verl then falls back to mean=0, std=1.
        mean, std = r.mean(), r.std()
        advantages[group] = (r - mean) / (std + eps)

    adv = advantages.detach().unsqueeze(-1)            # (B, 1), broadcast over tokens
    ratio = torch.exp(new_logps - old_logps.detach())  # (B, T), per token

    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv
    objective = torch.minimum(unclipped, clipped)

    mask = response_mask.to(objective.dtype)
    if length_norm:
        # Original GRPO: average over each response's own tokens, then over responses.
        lengths = mask.sum(-1)
        valid = lengths > 0
        if not bool(valid.any()):
            return new_logps.sum() * 0
        per_response = (objective * mask).sum(-1)[valid] / lengths[valid]
        return -per_response.mean()

    # Token-mean: one weight per real token (verl's default).
    denom = mask.sum()
    if denom <= 0:
        # Keep the graph connected: a Python 0.0 would break .backward() upstream.
        return new_logps.sum() * 0
    return -(objective * mask).sum() / denom''',
    "demo": """new_logps = torch.tensor([[-0.1, -0.2, -0.3], [-0.4, -0.5, 0.0]])
old_logps = torch.tensor([[-0.1, -0.3, -0.4], [-0.4, -0.4, 0.0]])
rewards = torch.tensor([1.0, 0.0])
group_ids = torch.tensor([0, 0])
response_mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.float32)
print('seq-mean (original):', grpo_token_loss(new_logps, old_logps, rewards, group_ids, response_mask).item())
print('token-mean (verl):  ', grpo_token_loss(new_logps, old_logps, rewards, group_ids, response_mask, length_norm=False).item())""",
}
