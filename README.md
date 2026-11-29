# Edge AI Lab 3: KV Cache Compression

Analysis and implementation of KV cache compression methods,
evaluated on an NVIDIA Tesla T4 using Google Colab.

## Overview

- **Part 1:** Compare generation time with and without KV cache,
  and analyze cache sizes across four language models.
- **Part 2:** Implement and evaluate token eviction methods.
- **Part 3:** Review RocketKV's two-stage compression approach.

## Implemented Methods

- MyKeyDiffPress
- KeepFirstLastPress
- MySnapKVPress
- MyPyramidKVPress

All **35 provided tests passed** in the course environment.

## RULER Results

Model: **Llama-3.2-3B-Instruct**, FP16  
Benchmark: **RULER 4K, 64 examples**  
Compression ratio: **0.5**, removing approximately 50% of the cache.

| Task | Full cache* | Knorm* | KeyDiff | SnapKV | KeyDiff aware | SnapKV aware |
|---|---:|---:|---:|---:|---:|---:|
| fwe | 93.75 | 87.50 | 85.42 | 87.50 | 81.25 | 87.50 |
| niah_single_2 | 100.00 | 68.75 | 100.00 | 50.00 | 100.00 | 100.00 |
| qa_1 | 87.50 | 50.00 | 75.00 | 87.50 | 81.25 | 87.50 |
| vt | 87.50 | 85.00 | 85.00 | 23.75 | 85.00 | 65.00 |
| **Average** | **92.19** | **72.81** | **86.36** | **62.19** | **86.88** | **85.00** |

Scores are percentages. *Full-cache and Knorm results are supplied
course references. KeyDiff and SnapKV results are my experimental runs.

Question-aware compression improves SnapKV's average score from
62.19 to 85.00, while KeyDiff changes from 86.36 to 86.88.
These observations are limited to this small evaluation subset.

## Files

- [Report](report.pdf)
- [Compression implementations](part2/my_presses.py)
- [Cache size calculation](part2/measure_cache.py)
- [Evaluation outputs](part2/results/)

## Reproduction

This repository contains submission files rather than the complete
lab environment. Running the scripts requires the original course
bundle, its pinned dependencies, and access to the required
Hugging Face models.

## Acknowledgments

Based on the Edge AI Lab 3 starter code and its bundled NVIDIA
kvpress snapshot. The report includes a literature review of
[RocketKV](https://arxiv.org/abs/2502.14051).
