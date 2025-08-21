#!/usr/bin/env python3
"""
Эксперимент по объединению голов внимания и измерению перплексии.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
from src.pruninghealing import DatasetLoader
import copy

def load_model():
    """Загрузка модели"""
    model_path = "../../src/checkpoints/tinyllama"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer

def load_validation_data(tokenizer, num_samples=50):
    """Загрузка валидационных данных C4"""
    dataset_loader = DatasetLoader(tokenizer)
    dataset_loader.load_c4(train_size=500, eval_size=50)
    
    samples = []
    for i, example in enumerate(dataset_loader.eval_dataset):
        if len(samples) >= num_samples:
            break
        
        if isinstance(example, dict):
            text = example.get("text") or example.get("input_ids") or str(example)
        else:
            text = str(example)
            
        if isinstance(text, str):
            tokens = tokenizer(text, truncation=True, max_length=512, 
                              padding=True, return_tensors="pt")
        else:
            tokens = {"input_ids": torch.tensor([text]) if not isinstance(text, torch.Tensor) else text.unsqueeze(0)}
            
        samples.append(tokens)
    
    return samples

def compute_perplexity(model, tokenizer, validation_data):
    """Вычисление нормализованной перплексии"""
    from src.pruninghealing.utils import calculate_perplexity
    
    # Преобразуем validation_data в формат dataset
    texts = []
    for sample in validation_data:
        input_ids = sample["input_ids"].squeeze(0)
        text = tokenizer.decode(input_ids, skip_special_tokens=True)
        texts.append({"text": text})
    
    # Создаем простой dataset-объект
    class SimpleDataset:
        def __init__(self, data):
            self.data = data
        def __iter__(self):
            return iter(self.data)
        def __len__(self):
            return len(self.data)
        def select(self, indices):
            return SimpleDataset([self.data[i] for i in indices])
    
    dataset = SimpleDataset(texts)
    return calculate_perplexity(model, tokenizer, dataset, max_samples=min(50, len(texts)), normalized=True)

def load_similar_pairs():
    """Загрузка похожих пар из файла"""
    similar_file = Path("similar_heads.txt")
    pairs = []
    
    with open(similar_file, 'r', encoding='utf-8') as f:
        for line in f:
            if "Слой" in line and "Голова" in line:
                parts = line.strip().split()
                layer_idx = int(parts[1].rstrip(':'))
                head_i = int(parts[3])
                head_j = int(parts[6])
                diff = float(parts[9])
                pairs.append((layer_idx, head_i, head_j, diff))
    
    return pairs

def merge_attention_heads(model, layer_idx, head_to_keep, head_to_remove):
    """Объединение голов внимания"""
    if layer_idx >= len(model.model.layers):
        return
        
    layer = model.model.layers[layer_idx]
    num_heads = model.config.num_attention_heads
    head_dim = model.config.hidden_size // num_heads
    
    if head_to_keep >= num_heads or head_to_remove >= num_heads:
        return
    
    with torch.no_grad():
        start_keep = head_to_keep * head_dim
        end_keep = (head_to_keep + 1) * head_dim
        start_remove = head_to_remove * head_dim
        end_remove = (head_to_remove + 1) * head_dim
        
        q_weight = layer.self_attn.q_proj.weight
        if end_keep <= q_weight.shape[0] and end_remove <= q_weight.shape[0]:
            q_weight[start_remove:end_remove] = q_weight[start_keep:end_keep].clone()
        
        k_weight = layer.self_attn.k_proj.weight
        if end_keep <= k_weight.shape[0] and end_remove <= k_weight.shape[0]:
            k_weight[start_remove:end_remove] = k_weight[start_keep:end_keep].clone()
        
        v_weight = layer.self_attn.v_proj.weight
        if end_keep <= v_weight.shape[0] and end_remove <= v_weight.shape[0]:
            v_weight[start_remove:end_remove] = v_weight[start_keep:end_keep].clone()

def run_merging_experiment(model, tokenizer, validation_data, similar_pairs):
    """Запуск эксперимента по объединению голов"""
    results = []
    
    initial_perplexity = compute_perplexity(model, tokenizer, validation_data)
    results.append({
        'step': 0,
        'merged_heads_percent': 0.0,
        'perplexity': initial_perplexity
    })
    print(f"Исходная перплексия: {initial_perplexity:.2f}")
    
    total_pairs = len(similar_pairs)
    merged_count = 0
    
    for i, (layer_idx, head_i, head_j, diff) in enumerate(similar_pairs):
        merge_attention_heads(model, layer_idx, head_i, head_j)
        merged_count += 1
        
        if (i + 1) % max(1, total_pairs // 10) == 0 or i == total_pairs - 1:
            perplexity = compute_perplexity(model, tokenizer, validation_data)
            percent_merged = (merged_count / total_pairs) * 100
            
            results.append({
                'step': i + 1,
                'merged_heads_percent': percent_merged,
                'perplexity': perplexity
            })
            
            print(f"Шаг {i+1}: {percent_merged:.1f}% голов объединено, перплексия: {perplexity:.2f}")
    
    return results

def save_results_and_plot(results):
    """Сохранение результатов и создание графика"""
    df = pd.DataFrame(results)
    csv_path = Path("perplexity_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Результаты сохранены в {csv_path}")
    
    plt.figure(figsize=(12, 8))
    plt.plot(df['merged_heads_percent'], df['perplexity'], 'b-o', linewidth=2, markersize=6)
    plt.xlabel('% Merged Heads', fontsize=24)
    plt.ylabel('Perplexity', fontsize=24)
    plt.title('Perplexity vs Percentage of Merged Attention Heads', fontsize=28)
    plt.xticks(fontsize=22)
    plt.yticks(fontsize=22)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_path = Path("perplexity_trend.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"График сохранен в {plot_path}")

def main():
    print("Загрузка модели...")
    model, tokenizer = load_model()
    
    print("Загрузка валидационных данных...")
    validation_data = load_validation_data(tokenizer)
    
    print("Загрузка похожих пар голов...")
    similar_pairs = load_similar_pairs()
    print(f"Найдено {len(similar_pairs)} похожих пар")
    
    print("Запуск эксперимента по объединению голов...")
    results = run_merging_experiment(model, tokenizer, validation_data, similar_pairs)
    
    print("Сохранение результатов...")
    save_results_and_plot(results)
    
    print("Эксперимент завершен!")

if __name__ == "__main__":
    main()