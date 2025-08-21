# LLM Compression Techniques

This repository contains implementations of large language model compression methods based on research into attention head redundancy in transformers.

## Project Description

This project is a practical implementation of the research presented in the scientific paper **"The Ridiculous Redundancy of Attention Heads"** (see `research_paper/84_The_Ridiculous_Redundancy_o.pdf`). The main idea is that many attention heads in large language models perform similar functions and can be merged without significant loss of model quality.

**Note**: This is the initial experiment conducted as part of a team research project. The complete implementation with iterative pruning, windowed pruning, and layer removal techniques will be added in future updates.

## Project Structure

```
LLM-Compression-Techniques-/
├── research_paper/                    # Original research paper
│   └── 84_The_Ridiculous_Redundancy_o.pdf
├── DL1 experiment/                    # L1 metric experiment
│   ├── extract_attention_matrices.py  # Extract attention matrices
│   ├── analyze_head_similarity.py     # Analyze head similarity
│   ├── head_merging_experiment.py     # Head merging
│   ├── run_experiment.py              # Main script
│   ├── perplexity_results.csv         # Experiment results
│   └── plots/                         # Visualizations
└── cos_sim_experiment/                # Cosine similarity experiment
    ├── compute_head_similarities.py   # Compute similarities
    ├── merge_heads_and_eval.py        # Merge and evaluate
    ├── plot_perplexities.py           # Plot results
    └── figures/                       # Visualization results
```

## Compression Methods

### 1. L1 Metric (DL1 experiment)
- Uses mean absolute difference of attention matrices
- Analyzes head similarity in Llama 3.1-8B model
- Progressively merges most similar heads
- Tracks model perplexity changes

### 2. Cosine Similarity (cos_sim_experiment)
- Applies cosine metric for similarity measurement
- Supports multiple models: Llama, Mistral, Phi2, Qwen
- Provides detailed result visualization

## Key Results

Experiments show that:
- Up to 100% of attention heads can be merged with controlled perplexity growth
- Initial perplexity: ~0.259
- Final perplexity after complete merging: ~0.736
- Largest perplexity increase occurs when merging 60-80% of heads

## Quick Start

### L1 Metric Experiment
```bash
cd "DL1 experiment"
python run_experiment.py
```

### Cosine Similarity Experiment
```bash
cd cos_sim_experiment
python compute_head_similarities.py --model_key llama3.1-8b
python merge_heads_and_eval.py --model_key llama3.1-8b --layer 5
python plot_perplexities.py
```

## Supported Models

- Llama 3.1-8B
- Llama 2-13B
- Mistral-7B
- Phi2
- Qwen-7B
- TinyLlama

## Requirements

- Python 3.8+
- PyTorch
- Transformers
- NumPy
- Matplotlib
- Seaborn

## Scientific Foundation

This code implements methods described in the research paper located in the `research_paper/` folder. The work demonstrates practical applicability of theoretical findings about transformer architecture redundancy and proposes efficient ways to compress models without critical quality loss.

## License

Project created for educational and research purposes based on open scientific publications.