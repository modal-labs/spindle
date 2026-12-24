from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True)
class SGLangParallelism:
    tp_size: int
    dp_size: int
    attn_dp_size: int

    @classmethod
    def from_options(cls, options: dict) -> Self:
        tp = options["tp_size"]
        dp = options.get("dp_size", 1)
        attention = options.get("attn_dp_size", 1)
        for name, size in (
            ("tp_size", tp),
            ("dp_size", dp),
            ("attn_dp_size", attention),
        ):
            if type(size) is not int or size < 1:
                raise ValueError(f"sglang.{name} must be a positive integer")
        # Older SGLang configs use dp_size for attention groups inside a TP group.
        if options.get("enable_dp_attention") and attention == 1:
            dp, attention = 1, dp
        if dp > 1 and attention > 1:
            raise ValueError("SGLang cannot combine dp_size and attn_dp_size above 1")
        if tp % attention:
            raise ValueError("sglang.attn_dp_size must divide tp_size")
        return cls(tp, dp, attention)

    @property
    def gpus(self) -> int:
        return self.tp_size * self.dp_size

    @property
    def ranks(self) -> int:
        return self.dp_size * self.attn_dp_size
