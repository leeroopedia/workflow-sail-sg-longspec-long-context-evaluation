# LongSpec Long Context Evaluation

> Benchmark LongSpec speculative decoding performance across long-context NLP tasks and mathematical reasoning problems.

## Overview

### What is this?

This pipeline evaluates [LongSpec](https://github.com/sail-sg/LongSpec), a speculative decoding system that accelerates large language model inference on long-context inputs. It measures how much faster LongSpec generates text compared to standard autoregressive decoding, across a variety of real-world tasks with inputs ranging from 1,200 to 262,000 tokens.

### Why use this?

After training a GLIDE draft model with LongSpec, you need to verify it actually delivers the expected speedup. This pipeline provides standardized benchmarking across two established evaluation suites, producing reproducible throughput (tokens/second) and acceptance rate metrics that let you compare inference methods and validate model quality.

### When to use this?

- After completing GLIDE draft model training, to validate inference speedup
- When comparing different speculative decoding strategies (vanilla, sequential, tree, MagicDec)
- When evaluating a new model checkpoint against baseline performance
- When testing LongSpec with different tree shapes or draft lengths

**Example use cases:**

- Benchmark a fine-tuned Vicuna-7B draft model on government report summarization
- Compare tree vs. sequential speculation throughput on code completion tasks
- Evaluate QwQ-32B-Preview with LongSpec on AIME 2024 math problems
- Measure acceptance rate across different context lengths

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (80GB VRAM recommended for 32B models)
- [Flash Attention 2](https://github.com/Dao-AILab/flash-attention) installed
- [Triton](https://github.com/openai/triton) installed

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-sail-sg-longspec-long-context-evaluation.git
cd workflow-sail-sg-longspec-long-context-evaluation
pip install -r requirements.txt
```

### Basic Usage

**Evaluate on LongBench (long-context NLP):**

```bash
python scripts/eval_longbench.py \
    --model_name vicuna7b \
    --task gov_report \
    --method tree \
    --data_path_prefix ./data/longbench
```

**Evaluate on AIME (mathematical reasoning):**

```bash
python scripts/eval_aime.py \
    --method tree \
    --id_min 60 --id_max 89 \
    --max_gen_len 20000
```

---

## Project Structure

```
workflow-sail-sg-longspec-long-context-evaluation/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default evaluation parameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py             # Data loading for LongBench and AIME
│   │   ├── model_registry.py     # Supported model configurations
│   │   └── prompts.py            # Task-specific prompt templates
│   ├── models/
│   │   ├── __init__.py
│   │   ├── llama.py              # Llama target model (modified for tree decoding)
│   │   ├── llama_glide.py        # Llama GLIDE draft model + generation methods
│   │   ├── qwen2.py              # Qwen2 target model (modified for tree decoding)
│   │   └── qwen2_glide.py        # Qwen2 GLIDE draft model + generation methods
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── model_loader.py       # Model/tokenizer initialization
│   │   └── runner.py             # Evaluation loop and metrics collection
│   └── kernels/
│       ├── __init__.py
│       └── triton_tree_attn.py   # Triton kernel for tree-masked attention
├── scripts/
│   ├── eval_longbench.py         # LongBench evaluation entry point
│   └── eval_aime.py              # AIME evaluation entry point
├── tests/
│   └── test_prompts.py           # Unit tests for prompt formatting
└── results/                      # Output directory for benchmark logs
```

**Why this structure?** The repository is organized as an evaluation/benchmarking pipeline. Model code (`src/models/`) is separated from evaluation logic (`src/inference/`) and data handling (`src/data/`), making it straightforward to add new benchmarks or model variants. Custom GPU kernels live in `src/kernels/` to keep hardware-specific code isolated.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_name` | Model to evaluate | `vicuna7b` |
| `--method` | Inference strategy: `vanilla`, `seq`, `tree`, `magicdec` | `tree` |
| `--task` | LongBench task name | `gov_report` |
| `--temperature` | Sampling temperature (0.0 = greedy) | `0.0` |
| `--max_gen_len` | Maximum tokens to generate | `1024` |
| `--gamma` | Draft sequence length (sequential mode) | `4` |
| `--tree_shape` | Tree branching factors | `4 16 16 16 16` |
| `--test_length` | Number of samples to evaluate (0 = all) | `0` |

### Supported Models

| Short Name | Target Model | Draft Model | Context Length | Family |
|-----------|-------------|------------|----------------|--------|
| `vicuna7b` | lmsys/vicuna-7b-v1.5-16k | sail/longspec-vicuna-7b-v1.5-16k | 16K | Llama |
| `vicuna13b` | lmsys/vicuna-13b-v1.5-16k | sail/longspec-vicuna-13b-v1.5-16k | 16K | Llama |
| `longchat7b` | lmsys/longchat-7b-v1.5-32k | sail/longspec-longchat-7b-v1.5-32k | 32K | Llama |
| `longchat13b` | lmsys/longchat-13b-16k | sail/longspec-longchat-13b-16k | 16K | Llama |
| `llama8b` | gradientai/Llama-3-8B-Instruct-262k | sail/longspec-Llama-3-8B-Instruct-262k | 262K | Llama |
| `qwq` | Qwen/QwQ-32B-Preview | sail/longspec-QwQ-32B-Preview | 131K | Qwen2 |

---

## Detailed Usage

### LongBench Evaluation

LongBench tests long-context comprehension across five tasks:

| Task | Description | Typical Context |
|------|-------------|----------------|
| `gov_report` | Government report summarization | 5K-16K tokens |
| `qmsum` | Meeting transcript Q&A | 5K-16K tokens |
| `multi_news` | Multi-document news summarization | 5K-16K tokens |
| `lcc` | Long code completion | 5K-16K tokens |
| `repobench-p` | Repository-level code completion | 5K-16K tokens |

**Data preparation:** Download LongBench data and place `.jsonl` files in a directory:

```bash
mkdir -p data/longbench
# Place gov_report.jsonl, qmsum.jsonl, etc. in data/longbench/
# Data available at: https://huggingface.co/datasets/sail/longspec-data
```

**Run all tasks with tree speculation:**

```bash
for task in gov_report qmsum multi_news lcc repobench-p; do
    python scripts/eval_longbench.py \
        --model_name vicuna7b \
        --task $task \
        --method tree \
        --data_path_prefix ./data/longbench
done
```

**Compare methods on a single task:**

```bash
# Vanilla autoregressive baseline
python scripts/eval_longbench.py --model_name vicuna7b --task lcc --method vanilla --data_path_prefix ./data/longbench

# Sequential speculation (gamma=4)
python scripts/eval_longbench.py --model_name vicuna7b --task lcc --method seq --gamma 4 --data_path_prefix ./data/longbench

# Tree speculation (default shape)
python scripts/eval_longbench.py --model_name vicuna7b --task lcc --method tree --data_path_prefix ./data/longbench
```

### AIME Evaluation

AIME tests mathematical reasoning with long chain-of-thought generation:

```bash
# Single problem (quick test)
python scripts/eval_aime.py --method tree --id_min 60 --id_max 60 --max_gen_len 200

# All AIME 2024 problems with full generation
python scripts/eval_aime.py --method tree --id_min 60 --id_max 89 --max_gen_len 20000
```

### Understanding the Output

Results are printed to stdout and saved to `results/output_{task}.txt`:

```
============================================================
LongBench Evaluation Results: gov_report
Model: lmsys/vicuna-7b-v1.5-16k
Draft: sail/longspec-vicuna-7b-v1.5-16k
Method: tree
Tree shape: [4, 16, 16, 16, 16]
------------------------------------------------------------
Samples evaluated: 50
Total tokens: 51200
Total time: 142.30s
Throughput: 359.80 tok/s
Acceptance rate: 3.42x
============================================================
```

**Key metrics:**
- **Throughput (tok/s):** Tokens generated per second. Compare against vanilla baseline to measure speedup.
- **Acceptance rate:** Ratio of total tokens (accepted + verification rounds) to verification rounds. Higher means the draft model matches the target well.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Adding a New Model

1. Add the model entry to `src/data/model_registry.py`
2. If it's a new model family, add a loader branch in `src/inference/model_loader.py`
3. Implement the model class in `src/models/`

---

## References

- [LongSpec: Long-Context Speculative Decoding](https://github.com/sail-sg/LongSpec) - Original repository
- [LongSpec Paper](https://arxiv.org/abs/2502.17421) - Research paper
- [LongBench](https://github.com/THUDM/LongBench) - Long-context benchmark suite
- [LongSpec Data](https://huggingface.co/datasets/sail/longspec-data) - Evaluation datasets

---

## License

This project follows the licensing of the [original LongSpec repository](https://github.com/sail-sg/LongSpec).
