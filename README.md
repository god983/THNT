# THNT: Temporal Higher-Order Neighborhood-Aware Nonnegative Tensor Factorization

Official implementation of **Temporal Higher-Order Neighborhood-Aware Nonnegative Tensor Factorization for Dynamic Community Detection (THNT)** with sparse CSR storage and matrix-free optimization.

## Repository Structure

- `model.py`: Core sparse THNT factorization (`fit_thnt`) and shared MLP community assignment (`infer_communities`).
- `evaluate.py`: Multi-seed evaluation script for dynamic network benchmarks (`D1`–`D6`).
- `data.zip`: Benchmark datasets (`D1`–`D6`).
- `requirements.txt`: Python package dependencies.

## Setup

```bash
pip install -r requirements.txt
unzip data.zip -d .
```

## Datasets

| ID | Network | Nodes | Edges | Snapshots | Communities |
|---|---|---:|---:|---:|---:|
| D1 | Primary School (Day 1) | 242 | 12,290 | 7 | 11 |
| D2 | Primary School (Day 2) | 242 | 12,714 | 8 | 11 |
| D3 | Workplace | 92 | 9,827 | 10 | 5 |
| D4 | High School 2011 | 126 | 28,561 | 4 | 4 |
| D5 | High School 2012 | 180 | 45,047 | 7 | 5 |
| D6 | Brain | 5,000 | 1,007,744 | 12 | 10 |

## Usage

Run evaluation on all datasets with default 5 random seeds:

```bash
python evaluate.py --datasets D1 D2 D3 D4 D5 D6
```

Run on a single dataset (e.g., `D1` or `D6` on GPU):

```bash
python evaluate.py --datasets D1 --seeds 2051 --device cpu
python evaluate.py --datasets D6 --seeds 2051 --device cuda
```
