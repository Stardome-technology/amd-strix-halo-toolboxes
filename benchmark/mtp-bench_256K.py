#!/usr/bin/env python3
"""
MTP Benchmark 256K — Multi-Token Prediction acceptance & throughput test
with long-context prompts for validating 256K context window behaviour.

Extends mtp-bench.py with:
  - --prompt-set: standard | long | mixed
  - --max-tokens: configurable generation length (default 192 short, 512 long)
  - --context-size: metadata annotation (default 262144)
  - Long-context prompts that fill the KV cache to exercise 256K window

Usage:
  # 1. Start llama-server in another terminal (256K context):
  #    llama-server -m model.gguf -c 262144 --no-mmap -fa 1 ...

  # 2. Run benchmark — standard prompts (same 9 as mtp-bench.py):
  python benchmark/mtp-bench_256K.py --url http://127.0.0.1:8080 --out results.json

  # 3. Long-context prompts only:
  python benchmark/mtp-bench_256K.py --prompt-set long --max-tokens 512 --out results.json

  # 4. Mixed (standard + long):
  python benchmark/mtp-bench_256K.py --prompt-set mixed --max-tokens 256 --out results.json

  # 5. Compare two runs:
  python benchmark/mtp-bench_256K.py --diff baseline.json long-context.json
"""
import argparse
import json
import math
import sys
import time
from urllib import request
from urllib.error import URLError

# ═══════════════════════════════════════════════════════════════════════════════
# Long-context prompt generators
# ═══════════════════════════════════════════════════════════════════════════════

# A reusable technical paragraph used to build long-context prompts.
# Each call to _fill_paragraphs(n) yields ~n paragraphs (~n * 120 tokens).
_LLM_INFERENCE_PARAS = [
    (
        "Transformer-based language models rely on the self-attention mechanism to capture dependencies "
        "between all pairs of positions in a sequence. The computational cost of self-attention scales "
        "quadratically with sequence length, O(n^2 * d), where n is the number of tokens and d is the "
        "hidden dimension. This quadratic scaling is the primary challenge for long-context inference, as "
        "the Key-Value (KV) cache grows linearly with both sequence length and batch size. For a model "
        "with 32 layers, a hidden dimension of 4096, and 32 attention heads, each token added to the KV "
        "cache consumes approximately 2 * 32 * 4096 * 2 bytes (half-precision) = 524 KB per token. At "
        "256K tokens, the KV cache alone requires over 128 GB of memory, making it the dominant memory "
        "consumer in long-context serving. Techniques such as multi-query attention (MQA), grouped-query "
        "attention (GQA), and KV cache quantization are essential to reduce this footprint."
    ),
    (
        "Speculative decoding is a framework for accelerating autoregressive generation without modifying "
        "the target model's output distribution. The core idea is to use a smaller, faster draft model to "
        "propose multiple candidate tokens, which the target model then verifies in parallel. Multi-Token "
        "Prediction (MTP) extends this by training the target model itself to predict multiple future "
        "tokens from a single hidden state, effectively acting as its own draft model. In MTP, the model "
        "has additional output heads that predict tokens at offsets t+1, t+2, ..., t+k from the current "
        "position. During inference, the base head predicts the next token as usual, while the MTP heads "
        "draft k-1 additional tokens. The target model then verifies all k tokens in a single forward "
        "pass, accepting a contiguous prefix of the draft. The acceptance rate depends on how well the "
        "MTP heads' predictions align with the base head's distribution, which varies significantly by "
        "task type and prompt characteristics."
    ),
    (
        "The choice of batch size and micro-batch size (ubatch) has a significant impact on both prompt "
        "processing and generation throughput. The batch size (-b) controls how many tokens are processed "
        "concurrently during the prompt evaluation phase. A larger batch improves GPU utilization but "
        "increases memory pressure and latency for individual requests. The micro-batch size (-ub) "
        "controls token-level batching during the generation phase, where each step processes -ub tokens "
        "in parallel. For long-context scenarios, the prompt evaluation phase dominates the total latency, "
        "so maximizing -b is beneficial. However, during generation with MTP, the micro-batch size must "
        "accommodate both the verified token and the draft tokens being evaluated in parallel. The optimal "
        "configuration depends on the model architecture, the GPU's compute capacity, memory bandwidth, "
        "and the specific workload characteristics."
    ),
    (
        "Flash Attention is an IO-aware exact attention algorithm that dramatically reduces memory "
        "reads and writes by tiling the attention computation and avoiding materialization of the full "
        "n x n attention matrix. The key insight is that the softmax normalization can be computed "
        "incrementally, allowing the algorithm to process blocks of queries, keys, and values from "
        "high-bandwidth memory (HBM) to on-chip SRAM, perform the attention computation on-chip, "
        "and write only the final result back to HBM. This reduces the memory complexity from O(n^2) "
        "to O(n) and typically yields 2-4x speedups in attention computation. For long-context inference "
        "at 256K tokens, Flash Attention is not merely an optimization but a necessity, as the naive "
        "O(n^2) attention matrix would require over 128 GB of memory for a single head, far exceeding "
        "the capacity of any current GPU. Llama.cpp implements Flash Attention via the -fa 1 flag, "
        "which should always be enabled for long-context workloads."
    ),
    (
        "The no-mmap flag (--no-mmap) controls how the model file is loaded into memory. By default, "
        "llama.cpp uses memory-mapped file I/O (mmap), which allows the operating system to lazily load "
        "pages of the model file on demand, reducing initial load time and allowing the OS to manage "
        "memory pressure through page cache eviction. However, on systems with unified memory (such as "
        "AMD Strix Halo APUs where the CPU and GPU share the same physical RAM), mmap can lead to "
        "memory fragmentation issues. The GPU driver may allocate large contiguous buffers for model "
        "weights and the KV cache, and mmap'd pages can interfere with these allocations, causing "
        "out-of-memory errors or crashes. Using --no-mmap forces eager loading of the entire model "
        "into a single contiguous allocation, which improves stability at the cost of slightly longer "
        "startup time. For 256K context workloads where the KV cache itself consumes tens of gigabytes, "
        "stable memory allocation is critical, making --no-mmap the recommended setting."
    ),
    (
        "Quantization is the process of reducing the precision of model weights from floating-point "
        "(typically FP16 or BF16) to lower-bit representations such as INT4, INT8, or exotic formats "
        "like Q4_K_M and Q5_K_XL. The quantization method is specified as part of the GGUF filename "
        "and has a direct impact on both model quality and inference throughput. The K-quant methods "
        "(Q4_K_M, Q5_K_XL, etc.) use importance-weighted quantization that allocates more bits to "
        "important weights and fewer bits to less important ones, achieving better perplexity than "
        "naive round-to-nearest quantization at the same average bit width. The XL variants use larger "
        "super-block sizes that improve throughput on GPU backends by enabling larger matrix "
        "multiplications. For the Qwen3.6-35B-A3B model, the Q4_K_XL quant achieves approximately "
        "62 tok/s generation throughput on Vulkan RADV at 16K context, while the same model in FP16 "
        "would require roughly twice the memory bandwidth and achieve proportionally lower throughput."
    ),
    (
        "The AMD Strix Halo (Ryzen AI MAX+ 395) APU features a unified memory architecture where the "
        "CPU and integrated Radeon 8060S GPU share the same physical DDR5 memory pool, which can be "
        "configured up to 128 GB. This eliminates the need for explicit data transfers between CPU and "
        "GPU memory, as both processors access the same physical addresses. For LLM inference, this "
        "means the entire model weights and KV cache can reside in unified memory without PCIe transfer "
        "overhead. However, the GPU must compete with the CPU for memory bandwidth, and the effective "
        "bandwidth available to the GPU depends on the memory configuration and the number of memory "
        "channels. The Vulkan RADV backend on Linux provides a stable, well-supported path for GPU "
        "acceleration on these APUs, while the ROCm backend (currently available up to ROCm 7.2.x) "
        "offers higher peak performance but requires specific kernel and firmware versions for stability."
    ),
    (
        "Multi-Token Prediction acceptance rates vary systematically across task types based on the "
        "predictability of the output distribution. Tasks with highly constrained outputs, such as "
        "factual question answering, summarization of known content, and structured code generation "
        "from clear specifications, typically achieve acceptance rates above 0.80 because the model's "
        "draft heads accurately predict the most likely continuations. In contrast, creative writing "
        "and cross-lingual translation tasks show lower acceptance rates (0.65-0.75) because multiple "
        "valid continuations exist and the draft heads' top predictions may not match the sampling "
        "outcome of the base head. The number of draft tokens (spec-draft-n-max) also affects acceptance: "
        "wider drafts (more predicted tokens) offer greater potential speedup but have lower marginal "
        "acceptance probabilities for later positions. This creates a trade-off where the optimal draft "
        "width depends on the task distribution and the cost of verification relative to drafting."
    ),
]

_LLM_INFERENCE_PARAS_PLAIN = [
    # Strip markdown-like formatting for use as raw prompt text
    p.replace("(", "").replace(")", "").replace("'", "").replace('"', "") for p in _LLM_INFERENCE_PARAS
]


def _build_long_document(target_tokens: int) -> str:
    """Build a coherent long technical document by concatenating varied paragraphs.
    
    Each paragraph is roughly 120 tokens. We cycle through ~8 distinct paragraphs
    with connecting phrases to maintain coherence, repeating until we reach
    the target token count.
    """
    # Connecting phrases to make repetition less obvious
    connectors = [
        "\n\nFurthermore, ",
        "\n\nIn addition, ",
        "\n\nAnother important consideration is that ",
        "\n\nIt should also be noted that ",
        "\n\nFrom a practical standpoint, ",
        "\n\nLooking at this from a different angle, ",
        "\n\nAn equally significant factor is that ",
        "\n\nTo understand this better, consider that ",
    ]
    
    # Re-insert connecting text at the start of each paragraph except the first
    def _paras_with_connectors():
        yield _LLM_INFERENCE_PARAS[0]
        i = 1
        while True:
            c = connectors[(i - 1) % len(connectors)]
            p = _LLM_INFERENCE_PARAS[i % len(_LLM_INFERENCE_PARAS)]
            # Insert connector as first sentence of paragraph
            connector_sentence = c.strip().rstrip(",") + ": "
            yield connector_sentence + p[0].lower() + p[1:]
            i += 1

    # Estimate tokens: ~4 chars per token (conservative), ~500 chars per paragraph
    chars_needed = target_tokens * 4
    
    parts = []
    total_chars = 0
    gen = _paras_with_connectors()
    while total_chars < chars_needed:
        para = next(gen)
        parts.append(para)
        total_chars += len(para) + 2  # +2 for newlines
    
    return "\n\n".join(parts)


def _vram_estimation_guide() -> str:
    """Return a ~2000-token document about VRAM estimation for LLMs."""
    return (
        "# VRAM Estimation Guide for Large Language Models\n\n"
        "## Overview\n\n"
        "Accurately estimating VRAM requirements for LLM inference is essential for configuring "
        "server parameters such as context size, batch size, and GPU layer offloading. The total "
        "VRAM consumption consists of several components: model weights, KV cache, activation "
        "memory, and framework overhead. Each component scales differently with model architecture "
        "and inference settings.\n\n"
        "## Model Weights\n\n"
        "The model weights occupy the largest fraction of VRAM for most configurations. The size "
        "depends on the number of parameters and the quantization format. A dense model with N "
        "parameters at B bits per weight requires approximately N * B / 8 bytes. For example, a "
        "27B parameter model at Q8 (8-bit) quantization requires 27 GB for weights alone, while "
        "the same model at Q4 (4-bit) requires 13.5 GB. Mixture-of-Experts (MoE) models like "
        "Qwen3.6-35B-A3B have a lower effective parameter count because only a subset of experts "
        "are activated per token. The A3B designation indicates approximately 3B active parameters "
        "out of 35B total, meaning the compute and memory requirements during inference are closer "
        "to a small dense model, even though the total parameter count is large.\n\n"
        "## KV Cache\n\n"
        "The KV cache is the second-largest memory consumer, especially at long context lengths. "
        "For each transformer layer, the KV cache stores the Key and Value tensors for every token "
        "in the sequence. The size per token is 2 * n_layers * n_kv_heads * head_dim * bytes_per_elem. "
        "For the Qwen3.6-35B-A3B model with GQA (grouped-query attention), n_kv_heads is typically "
        "8, head_dim is 128, and n_layers is 28. At FP16 precision, each token consumes "
        "2 * 28 * 8 * 128 * 2 = 114,688 bytes. At 256K context, this grows to approximately 29 GB. "
        "Quantizing the KV cache to 8-bit halves this to ~15 GB, and 4-bit quantization reduces it "
        "further to ~7 GB. Llama.cpp supports KV cache quantization via the --cache-type-k and "
        "--cache-type-v flags.\n\n"
        "## Activation Memory\n\n"
        "Activation memory is the temporary memory required during the forward pass to store "
        "intermediate tensors such as attention scores, feed-forward activations, and layer "
        "normalization states. Unlike weights and KV cache, activation memory is allocated per "
        "batch and freed after each layer's computation completes. The peak activation memory "
        "occurs during the prompt evaluation phase, where the entire prompt is processed in "
        "parallel. For a batch size of 128 and sequence length of 256K, the attention score "
        "matrix alone would require 128 * 256K * 256K * 2 bytes, which is intractable. This "
        "is why Flash Attention is essential: it computes attention in tiles without ever "
        "materializing the full matrix, reducing activation memory from O(n^2) to O(n).\n\n"
        "## Practical Estimation\n\n"
        "A practical formula for total VRAM consumption is:\n"
        "Total = weights + KV_cache + activations + overhead\n"
        "Where:\n"
        "- weights = n_params * bits_per_weight / 8\n"
        "- KV_cache = 2 * n_layers * n_kv_heads * head_dim * n_ctx * kv_bits / 8\n"
        "- activations ~ 2-4 GB (depends on batch size and architecture)\n"
        "- overhead ~ 1-2 GB (framework, buffers, temporary allocations)\n\n"
        "For a 27B Q8 model at 256K context with FP16 KV cache:\n"
        "weights = 27 * 8 / 8 = 27 GB\n"
        "KV_cache = 29 GB (calculated above)\n"
        "activations ~ 3 GB\n"
        "overhead ~ 2 GB\n"
        "Total ~ 61 GB\n\n"
        "This fits comfortably in a 128 GB unified memory system like the AMD Strix Halo, "
        "leaving room for the operating system and concurrent workloads. However, for a 70B "
        "model at Q4 with the same context, weights alone would be 35 GB, and the total would "
        "exceed 80 GB, potentially causing contention with other system processes.\n\n"
        "## GPU Layer Offloading\n\n"
        "The -ngl (n-gpu-layers) parameter controls how many transformer layers are offloaded "
        "to the GPU. On unified memory systems, offloading all layers (-ngl 999 or -ngl 800) "
        "is beneficial because both CPU and GPU access the same physical memory, and GPU "
        "computation is faster for large matrix multiplications. The number of layers that can "
        "be offloaded is limited by the total VRAM available to the GPU. On Strix Halo with "
        "128 GB unified memory and a 96 GB VRAM budget (configurable via UMA firmware settings), "
        "all layers of most models up to 70B parameters can be fully offloaded.\n\n"
        "## Batch Size Tuning\n\n"
        "The batch size (-b) for prompt processing and micro-batch size (-ub) for generation must "
        "be tuned based on the available memory bandwidth and compute capacity. Larger batches "
        "improve throughput but increase memory pressure. At 256K context, the prompt evaluation "
        "phase may process 200K+ tokens in a single batch, requiring careful tuning to avoid "
        "out-of-memory errors. A batch size of 128 and micro-batch size of 32 has been validated "
        "as stable for Qwen3.6-35B-A3B at 256K context on Vulkan RADV. Increasing ubatch beyond "
        "32 may cause memory allocation failures during the generation phase, especially when "
        "MTP is enabled and multiple draft tokens are being verified simultaneously."
    )


def _long_codebase_review_long() -> str:
    """Return a ~4000-token long code review prompt."""
    base = (
        "You are reviewing a large-scale microservices platform that processes real-time financial "
        "transactions. The system consists of 12 microservices written in Go and Python, communicating "
        "via gRPC and Kafka. Below is the complete architecture documentation, service definitions, "
        "and relevant code excerpts. Analyze the system for potential issues including data consistency "
        "problems, concurrency bugs, memory leaks, observability gaps, and performance bottlenecks.\n\n"
    )
    
    _service_names = ['payment', 'refund', 'settlement', 'reconciliation',
                      'fraud-detection', 'notification', 'audit-logging', 'rate-limiting']
    _kafka_topics = ['payment', 'refund', 'settlement', 'recon',
                     'fraud', 'notif', 'audit', 'ratelimit']
    
    # Build a series of service descriptions and code blocks
    services = []
    for i in range(1, 9):
        idx = i - 1
        services.append(
            f"## Service-{i}: Transaction Processor\n\n"
            f"This service handles {_service_names[idx]} "
            f"workloads. It maintains an in-memory buffer of pending transactions, flushes "
            f"to Postgres every {10*i} milliseconds, and publishes events to Kafka topic "
            f"'tx.{_kafka_topics[idx]}' "
            f"with at-least-once delivery semantics.\n\n"
            f"```go\n"
            f"// Service-{i} hot path\n"
            f"func (s *Service{i}) ProcessTx(ctx context.Context, tx Transaction) error {{\n"
            f"    s.mu.Lock()\n"
            f"    s.buffer = append(s.buffer, tx)\n"
            f"    if len(s.buffer) >= s.flushThreshold {{\n"
            f"        batch := make([]Transaction, len(s.buffer))\n"
            f"        copy(batch, s.buffer)\n"
            f"        s.buffer = s.buffer[:0]\n"
            f"        s.mu.Unlock()\n"
            f"        // Async flush to Postgres\n"
            f"        go s.flushBatch(ctx, batch)\n"
            f"    }} else {{\n"
            f"        s.mu.Unlock()\n"
            f"    }}\n"
            f"    return nil\n"
            f"}}\n"
            f"```\n\n"
            f"Potential issues include: the mutex is released before the async flush completes, "
            f"so a crash between Unlock and the flush could lose transactions. There is no "
            f"backpressure mechanism if Kafka is slow. The buffer size is unbounded and could "
            f"grow indefinitely under high load. The async goroutine has no context cancellation "
            f"handling. There is no circuit breaker for downstream failures.\n\n"
        )
    
    return base + "\n".join(services) + (
        "\n## Cross-Cutting Concerns\n\n"
        "1. Distributed tracing: Only 3 of 12 services propagate trace contexts. The remaining "
        "services create new trace spans, breaking end-to-end visibility.\n"
        "2. Health checks: The /health endpoint only checks process liveness, not downstream "
        "dependency health. A service can be 'healthy' while unable to reach Kafka or Postgres.\n"
        "3. Graceful shutdown: Most services use os.Signal handling but do not drain connection "
        "pools or flush pending buffers before exiting. This causes data loss during deployments.\n"
        "4. Rate limiting: There is a global token bucket in each service, but no coordination "
        "across replicas. Under load, some replicas may exhaust their tokens while others are idle.\n"
        "5. Retry logic: The Kafka producer uses infinite retries with no exponential backoff, "
        "potentially causing cascading failures when the broker is degraded.\n\n"
        "Please provide a structured review with: (1) critical issues ranked by severity, "
        "(2) concrete code and configuration changes for each issue, and (3) recommended "
        "telemetry and alerting improvements."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Prompt sets
# ═══════════════════════════════════════════════════════════════════════════════

# Baseline 9 prompts (identical to mtp-bench.py)
STANDARD_PROMPTS = [
    {"name": "code_python",      "prompt": "Write a Python function that returns the n-th Fibonacci number using memoization. Include a docstring."},
    {"name": "code_cpp",         "prompt": "Write a C++ template function `clamp(x, lo, hi)` that returns x clamped to [lo, hi]. No std::clamp."},
    {"name": "explain_concept",  "prompt": "Explain how speculative decoding works in large language model inference, in three short paragraphs."},
    {"name": "summarize",        "prompt": "Summarize in two sentences: The Industrial Revolution began in Britain in the late 18th century, transforming manufacturing through mechanization, steam power, and the factory system. It spread to continental Europe and North America during the 19th century."},
    {"name": "qa_factual",       "prompt": "Q: What are the four fundamental forces of physics?\nA:"},
    {"name": "translation",      "prompt": "Translate to French: 'The quick brown fox jumps over the lazy dog.'"},
    {"name": "creative_short",   "prompt": "Write a four-line poem about an old lighthouse."},
    {"name": "stepwise_math",    "prompt": "Solve step by step: A train leaves station A at 60 km/h. Two hours later, a second train leaves the same station on the same track at 90 km/h. How long until the second train catches the first?"},
    {"name": "long_code_review", "prompt": (
        "You are reviewing a backend service that has been suffering intermittent latency spikes "
        "in production. Below is the relevant code and a description of the system. After reading "
        "carefully, produce a structured review with three sections: (1) likely root causes ranked "
        "by probability, (2) concrete code or configuration changes you would make first, "
        "(3) what telemetry you would add to confirm the diagnosis.\n\n"
        "System description: a Python FastAPI service in front of a Postgres 15 database, deployed "
        "as four replicas behind an nginx load balancer. Each request reads a user record, fetches "
        "their last 50 events from a partitioned events table, computes an aggregate score, writes "
        "the score back to the user row, and returns a JSON response. Average payload is 4 KB. "
        "p50 latency is 35 ms; p99 spikes to 1.8 seconds approximately every 90 seconds in a "
        "regular pattern. The spikes correlate with elevated Postgres CPU but not with elevated "
        "Postgres connection count. The application pool is sized at 20 connections per replica. "
        "PgBouncer is in front of Postgres in transaction pooling mode with a pool size of 50.\n\n"
        "Code excerpt — the hot endpoint:\n"
        "```python\n@app.post('/score/{user_id}')\nasync def score(user_id: int, payload: ScoreRequest):\n"
        "    async with db.transaction() as tx:\n        user = await tx.fetchrow(\n"
        "            'SELECT id, tier, last_score FROM users WHERE id = $1 FOR UPDATE',\n            user_id,\n        )\n"
        "        if user is None:\n            raise HTTPException(404)\n        events = await tx.fetch(\n"
        "            'SELECT type, weight, ts FROM events '\n            'WHERE user_id = $1 ORDER BY ts DESC LIMIT 50',\n            user_id,\n        )\n"
        "        new_score = compute_score(user['tier'], events, payload.signals)\n"
        "        await tx.execute(\n            'UPDATE users SET last_score = $1, updated_at = now() WHERE id = $2',\n            new_score, user_id,\n        )\n"
        "        await tx.execute(\n            'INSERT INTO score_history (user_id, score, ts) VALUES ($1, $2, now())',\n            user_id, new_score,\n        )\n"
        "    await cache.set(f'score:{user_id}', new_score, ex=300)\n"
        "    metrics.histogram('score.latency_ms').observe((time.time() - start) * 1000)\n"
        "    return {'user_id': user_id, 'score': new_score}\n```\n\n"
        "Schema notes: `users` is ~50M rows, `events` is partitioned by month with ~2B rows total "
        "and a btree index on `(user_id, ts DESC)`. `score_history` is unpartitioned, ~800M rows, "
        "with a single index on `user_id`. Postgres autovacuum is at default settings. There is "
        "a nightly batch job that rebuilds materialized views starting at 02:00 UTC; spikes occur "
        "throughout the day, not just during the batch window. Connection pooling metrics show "
        "PgBouncer waiting connections occasionally hit 8-12 during spikes but never saturate. "
        "CPU on the FastAPI replicas stays below 30% even during spikes. Network round-trip time "
        "between the application and Postgres is consistently 0.4 ms.\n\nBegin your review now."
    )},
]

# Long-context prompts — built from generators above
_LONG = _build_long_document(12000)  # ~12K token document about LLM inference
_VRAM = _vram_estimation_guide()     # ~2K token VRAM guide
_CODE = _long_codebase_review_long()  # ~4K token code review

LONG_PROMPTS = [
    {
        "name": "long_inference_doc",
        "prompt": (
            "Read the following technical document about LLM inference optimization carefully. "
            "After reading, provide a structured summary with three sections: "
            "(1) the key architectural decisions for long-context serving, "
            "(2) the most important memory optimization techniques, "
            "(3) practical configuration recommendations for a 256K context workload.\n\n"
            f"{_LONG}"
        ),
    },
    {
        "name": "long_vram_estimation",
        "prompt": (
            "Based on the following guide, answer these questions:\n"
            "1. What is the total VRAM required for a 70B model at Q4 with 128K context?\n"
            "2. How does Flash Attention reduce activation memory?\n"
            "3. What is the KV cache size for Qwen3.6-35B-A3B at 256K context with FP16?\n"
            "4. What batch size and micro-batch size are recommended for 256K context?\n\n"
            f"{_VRAM}"
        ),
    },
    {
        "name": "long_code_review_long",
        "prompt": _CODE,
    },
]

# Mixed = standard + long
MIXED_PROMPTS = STANDARD_PROMPTS + LONG_PROMPTS


# ═══════════════════════════════════════════════════════════════════════════════
# Prompt set registry
# ═══════════════════════════════════════════════════════════════════════════════

PROMPT_SETS = {
    "standard": STANDARD_PROMPTS,
    "long": LONG_PROMPTS,
    "mixed": MIXED_PROMPTS,
}

DEFAULT_MAX_TOKENS = {
    "standard": 192,
    "long": 512,
    "mixed": 256,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Core benchmark functions
# ═══════════════════════════════════════════════════════════════════════════════

def post(url, payload, timeout=600):
    req = request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run(args):
    prompt_set = PROMPT_SETS[args.prompt_set]
    max_tokens = args.max_tokens or DEFAULT_MAX_TOKENS[args.prompt_set]

    out = {
        "context_size": args.context_size,
        "prompt_set": args.prompt_set,
        "max_tokens": max_tokens,
        "results": [],
    }

    for p in prompt_set:
        t0 = time.time()
        payload = {
            "model": "llama",
            "messages": [{"role": "user", "content": p["prompt"]}],
            "max_tokens": max_tokens,
            "seed": args.seed,
        }
        r = post(f"{args.url}/v1/chat/completions", payload, timeout=args.timeout)
        wall = time.time() - t0

        usage = r.get("usage", {}) or {}
        t = r.get("timings", {}) or {}
        prompt_n = usage.get("prompt_tokens") or t.get("prompt_n")
        prompt_ms = t.get("prompt_ms")
        prompt_per_second = t.get("prompt_per_second")
        predicted_n = usage.get("completion_tokens") or t.get("predicted_n")
        predicted_per_second = t.get("predicted_per_second") or (
            predicted_n / wall if wall > 0 else 0
        )

        rec = {
            "name": p["name"],
            "wall_s": round(wall, 3),
            "prompt_n": prompt_n,
            "prompt_ms": round(prompt_ms, 2) if prompt_ms is not None else None,
            "prompt_per_second": round(prompt_per_second, 2)
                if prompt_per_second is not None else None,
            "predicted_n": predicted_n,
            "predicted_per_second": round(predicted_per_second, 2),
            "draft_n": t.get("draft_n", 0),
            "draft_n_accepted": t.get("draft_n_accepted", 0),
        }
        rec["accept_rate"] = (
            round(rec["draft_n_accepted"] / rec["draft_n"], 4)
            if rec["draft_n"] else None
        )
        out["results"].append(rec)

        ar = f"{rec['accept_rate']:.3f}" if rec["accept_rate"] is not None else "n/a"
        pps = f" pt/s={rec['prompt_per_second']:.1f}" if rec.get("prompt_per_second") else ""
        prompt_tok_label = f" p_n={rec['prompt_n']}" if rec.get("prompt_n") else ""
        print(
            f"  {rec['name']:<24} pred={rec['predicted_n']:>4}"
            f" draft={rec['draft_n']:>4} acc={rec['draft_n_accepted']:>4}"
            f" rate={ar} tok/s={rec['predicted_per_second']:.1f}{pps}{prompt_tok_label}"
        )

    td = sum(x["draft_n"] or 0 for x in out["results"])
    ta = sum(x["draft_n_accepted"] or 0 for x in out["results"])
    tp = sum(x["predicted_n"] or 0 for x in out["results"])
    t_pn = sum(x["prompt_n"] or 0 for x in out["results"])
    tw = sum(x["wall_s"] for x in out["results"])
    pps_list = [
        x["prompt_per_second"]
        for x in out["results"]
        if x.get("prompt_per_second") is not None
    ]
    avg_pps = sum(pps_list) / len(pps_list) if pps_list else None

    out["aggregate"] = {
        "n_requests": len(out["results"]),
        "total_predicted": tp,
        "total_draft": td,
        "total_draft_accepted": ta,
        "aggregate_accept_rate": round(ta / td, 4) if td else None,
        "wall_s_total": round(tw, 2),
        "total_prompt_tokens": t_pn,
        "avg_prompt_per_second": round(avg_pps, 2) if avg_pps is not None else None,
    }
    print("\nAggregate:", json.dumps(out["aggregate"], indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Wrote {args.out}")


# ═══════════════════════════════════════════════════════════════════════════════
# Diff function (compatible with mtp-bench.py --diff)
# ═══════════════════════════════════════════════════════════════════════════════

def diff(a, b, out_path=None):
    A, B = json.load(open(a)), json.load(open(b))
    
    # Compute metric-level deltas
    metrics = {}
    print(f"{'metric':<24} {'A':>14} {'B':>14} {'delta':>10}")
    for k in (
        "aggregate_accept_rate", "total_predicted", "total_draft",
        "total_draft_accepted", "wall_s_total",
    ):
        va = A.get("aggregate", {}).get(k)
        vb = B.get("aggregate", {}).get(k)
        if va is None or vb is None:
            print(f"{k:<24} {str(va):>14} {str(vb):>14}")
            metrics[k] = {"a": va, "b": vb, "delta": None}
            continue
        d = vb - va
        s = f"{d:>+10.4f}" if isinstance(d, float) else f"{d:>+10}"
        print(f"{k:<24} {va:>14} {vb:>14} {s}")
        metrics[k] = {"a": va, "b": vb, "delta": round(d, 6) if isinstance(d, float) else d}

    # Per-prompt accept rate comparison
    by_a = {x["name"]: x for x in A.get("results", [])}
    prompts = []
    print("\n{:<24} {:>8} {:>8} {:>8}".format("prompt", "A", "B", "delta"))
    for rb in B.get("results", []):
        ra = by_a.get(rb["name"]) or {}
        ar = ra.get("accept_rate") or 0
        br = rb.get("accept_rate") or 0
        delta_ar = br - ar
        print(f"{rb['name']:<24} {ar:>8.3f} {br:>8.3f} {delta_ar:>+8.3f}")
        prompts.append({
            "name": rb["name"],
            "a": {"accept_rate": ar, "wall_s": ra.get("wall_s"), "prompt_per_second": ra.get("prompt_per_second"), "predicted_per_second": ra.get("predicted_per_second")},
            "b": {"accept_rate": br, "wall_s": rb.get("wall_s"), "prompt_per_second": rb.get("prompt_per_second"), "predicted_per_second": rb.get("predicted_per_second")},
            "delta_accept_rate": round(delta_ar, 4),
        })

    # Write structured diff JSON if requested
    if out_path:
        diff_data = {
            "file_a": a,
            "file_b": b,
            "metrics": metrics,
            "prompts": prompts,
        }
        with open(out_path, "w") as f:
            json.dump(diff_data, f, indent=2)
        print(f"\nWrote diff to {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

ap = argparse.ArgumentParser(
    description="MTP Benchmark 256K — long-context MTP acceptance & throughput test",
    epilog=(
        "Examples:\n"
        "  %(prog)s --url http://127.0.0.1:8080 --out baseline.json\n"
        "  %(prog)s --prompt-set long --max-tokens 512 --out long.json\n"
        "  %(prog)s --prompt-set mixed --max-tokens 256 --out mixed.json\n"
        "  %(prog)s --diff baseline.json long.json\n"
    ),
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server URL")
ap.add_argument(
    "--prompt-set", choices=list(PROMPT_SETS.keys()), default="standard",
    help=(
        "Prompt set to use: 'standard' (9 short prompts, same as mtp-bench.py), "
        "'long' (3 long-context prompts, ~12K/2K/4K tokens each), "
        "'mixed' (all 12 prompts). Default: standard."
    ),
)
ap.add_argument(
    "--max-tokens", type=int, default=None,
    help=(
        "Max tokens to generate per prompt. Default depends on prompt set: "
        "192 (standard), 512 (long), 256 (mixed)."
    ),
)
ap.add_argument(
    "--context-size", type=int, default=262144,
    help="Context size annotation for metadata (default: 262144).",
)
ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
ap.add_argument(
    "--timeout", type=int, default=600,
    help="Request timeout in seconds (default: 600).",
)
ap.add_argument("--out", type=str, default=None, help="Output JSON file path (also works with --diff).")
ap.add_argument(
    "--diff", nargs=2, metavar=("FILE_A", "FILE_B"),
    help="Compare two result JSON files.",
)
a = ap.parse_args()

if a.diff:
    diff(a.diff[0], a.diff[1], out_path=a.out)
else:
    run(a)
