<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Mixed precision training

Full precision (fp32) training stores and computes everything in 32 bits. Mixed precision uses fp16 or bf16 for the compute-intensive forward and backward passes, while keeping an fp32 copy of the weights for the optimizer update. Compute is faster, weight and activation memory are reduced, and training stability is preserved.

```text
┌─────────────────────────────────────────────────────┐
│           MIXED PRECISION TRAINING LOOP             │
│                                                     │
│  fp32 master weights ──cast──▶ fp16/bf16            │
│         ▲                          │                │
│         │                    FORWARD (autocast)     │
│         │                    matmuls in fp16/bf16   │
│         │                    reductions stay fp32   │
│         │                          │ loss           │
│         │                    LOSS SCALE ×S  ──fp16  │
│         │                          │                │
│         │                    BACKWARD               │
│         │                    grads in fp16/bf16     │
│         │                          │                │
│         │                    UNSCALE ÷S    ──fp16   │
│         │                    check inf/nan          │
│         │                    cast grads → fp32      │
│         └────────────────────────── optimizer.step  │
└─────────────────────────────────────────────────────┘
```

Set [`~TrainingArguments.bf16`] or [`~TrainingArguments.fp16`] to `True` to enable mixed precision training. Both are 16-bit types, but bf16 has the same exponent range as fp32 so it almost never overflows. Use bf16 on Ampere or newer GPUs (A100, H100) and fall back to fp16 on older hardware like V100 or T4.

[Autocast](https://docs.pytorch.org/docs/stable/amp.html#autocasting) doesn't change the dtype of the parameters, so the fp32 master weights have to come from how the model is loaded. [`~PreTrainedModel.from_pretrained`] loads a checkpoint in its saved dtype when you don't pass `dtype`, and most checkpoints are saved in bf16. When the dtype was chosen this way, [`Trainer`] casts the trainable bf16/fp16 parameters to fp32 before it creates the optimizer and logs a warning. The optimizer states follow the parameter dtype, so they are fp32 as well.

- The cast doubles the memory of the trainable parameters, their gradients, and their optimizer states compared to training in bf16/fp16.
- Frozen parameters keep their dtype, for example the base model under a LoRA adapter.
- Without `bf16=True` or `fp16=True`, a model with both frozen and trainable bf16/fp16 parameters (a frozen body under a trainable head, for example) keeps its loaded dtype, because the two dtypes would meet in a matmul without autocast to cast them.
- DeepSpeed and FSDP are left alone, because they keep their own fp32 copy of the weights under mixed precision.
- An explicit `dtype`, including `dtype="auto"`, is always respected.

```py
from transformers import TrainingArguments

args = TrainingArguments(..., bf16=True)
args = TrainingArguments(..., fp16=True)
```

If your model is numerically stable in bf16/fp16, you can skip mixed precision entirely and load and train directly in bf16/fp16. This avoids the fp32 copy of the weights in memory. Pass the dtype explicitly so [`Trainer`] keeps it.

```py
import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16)
```

Without fp32 master weights, an update smaller than half the gap between a weight and its neighboring bf16 value rounds back to the old weight. At the learning rates common for fine-tuning, this can drop a large share of the updates, depending on the scale of the weights.

## tf32

[tf32](https://blogs.nvidia.com/blog/tensorfloat-32-precision-format/) is a compute mode on Ampere GPUs that uses 10-bit mantissa for matmuls instead of 23-bits. This can give you a speedup, especially when paired with bf16/fp16. PyTorch enables tf32 for matmuls by default on Ampere and newer GPUs, but setting it explicitly in [`TrainingArguments`] ensures it's active regardless of the PyTorch version or environment defaults.

```py
from transformers import TrainingArguments

args = TrainingArguments(..., bf16=True, tf32=True)
```

## Next steps

- See the [Kernels](./kernels) guide to learn how to speed up training with custom fused kernels.
- See the [torch.compile](./torch_compile) guide to learn how to compile the forward and backward pass for additional throughput.
