"""The forward of PEFT's LoRA ``Linear`` for one plain active adapter: the operations of PEFT's own forward, in its
order and on its dtypes, without the per-call argument and adapter bookkeeping. Installed on the class at import."""

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.models.gradient_checkpointing import patch_layer_forward

peft_linear_forward = LoraLinear.forward


def single_adapter_forward(self: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """What ``peft_linear_forward`` returns, bit for bit. Each call reads the adapter state again and hands every case
    but one plain active adapter (extra arguments, a subclass, disabled, merged, several or no adapters, a variant
    such as DoRA) to ``peft_linear_forward``."""
    if args or kwargs or self.__class__ is not LoraLinear or self._disable_adapters or self.merged_adapters:
        return peft_linear_forward(self, x, *args, **kwargs)
    adapter = self._active_adapter
    if adapter.__class__ is not str:
        if len(adapter) != 1:
            return peft_linear_forward(self, x)
        adapter = adapter[0]
    modules = self._modules
    lora_a = modules["lora_A"]._modules.get(adapter)
    if lora_a.__class__ is not nn.Linear or adapter in self.lora_variant:
        return peft_linear_forward(self, x)
    result = modules["base_layer"](x)
    adapter_dtype = lora_a.weight.dtype
    if x.dtype != adapter_dtype:
        x = self._cast_input_dtype(x, adapter_dtype)
    dropout = modules["lora_dropout"]._modules[adapter]
    update = modules["lora_B"]._modules[adapter](lora_a(dropout(x))) * self.scaling[adapter]
    return (result + update).to(result.dtype)


patch_layer_forward(LoraLinear, single_adapter_forward)
