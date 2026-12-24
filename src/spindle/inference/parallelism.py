from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True)
class SGLangParallelism:
    tp_size: int
    dp_size: int
    attn_dp_size: int

    @classmethod
    def from_options(cls, options: dict, gpus: int | None = None) -> Self:
        if gpus is not None and (type(gpus) is not int or gpus < 1):
            raise ValueError("inference_gpus_per_node must be a positive integer")
        legacy_attention = options.get("enable_dp_attention", False)
        if type(legacy_attention) is not bool:
            raise ValueError("sglang.enable_dp_attention must be true or false")
        dp = _size(options, "dp_size")
        attention = _size(options, "attn_dp_size")
        ep = _size(options, "ep_size")
        cp = _size(options, "attn_cp_size")
        moe_dp = _size(options, "moe_dp_size")
        dwdp = _size(options, "dwdp_size")
        # SGLang's deprecated enable_dp_attention uses dp_size for attention groups.
        if legacy_attention and attention == 1:
            dp, attention = 1, dp
        if dwdp > 1:
            if dp > 1:
                raise ValueError("SGLang cannot combine dp_size and dwdp_size above 1")
            # SGLang's DWDP hook overrides the attention and expert groups.
            attention, ep, moe_dp = dwdp, dwdp, 1
        if dp > 1 and attention > 1:
            raise ValueError("SGLang cannot combine dp_size and attn_dp_size above 1")
        if "tp_size" in options:
            tp = _size(options, "tp_size")
        elif gpus is None:
            raise ValueError("sglang.tp_size is required without a GPU allocation")
        elif gpus % dp:
            raise ValueError(
                f"sglang.dp_size={dp} must divide the replica GPU allocation of {gpus}"
            )
        else:
            tp = gpus // dp
        if gpus is not None and tp * dp != gpus:
            raise ValueError(
                f"sglang.tp_size={tp} with dp_size={dp} requires {tp * dp} GPUs, "
                f"but the replica GPU allocation is {gpus}"
            )
        if dwdp > 1 and dwdp != tp:
            raise ValueError("sglang.dwdp_size must equal tp_size")
        if moe_dp > 1:
            if moe_dp != cp:
                raise ValueError("sglang.moe_dp_size must equal attn_cp_size")
            if ep > 1 and ep * moe_dp != tp:
                raise ValueError("sglang.ep_size * moe_dp_size must equal tp_size")
        if tp % attention:
            raise ValueError("sglang.attn_dp_size must divide tp_size")
        if tp % (attention * cp):
            raise ValueError("sglang.attn_dp_size * attn_cp_size must divide tp_size")
        if tp % ep:
            raise ValueError("sglang.ep_size must divide tp_size")
        return cls(tp, dp, attention)

    def request_capacity(self, max_running_requests: int) -> int:
        per_rank = max_running_requests // self.attn_dp_size
        return per_rank * self.ranks

    @property
    def ranks(self) -> int:
        return self.dp_size * self.attn_dp_size


def _size(options: dict, name: str) -> int:
    size = options.get(name, 1)
    if type(size) is not int or size < 1:
        raise ValueError(f"sglang.{name} must be a positive integer")
    return size
