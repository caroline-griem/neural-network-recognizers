# src/recognizers/neural_networks/probe_position.py

import argparse
import json
import pathlib
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def train_position_probe(X_train, y_train, input_dim, epochs=15, batch_size=64):
    """Trains a linear regression probe to predict token position index."""
    probe = nn.Linear(input_dim, 1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(probe.parameters(), lr=0.005)
    
    dataset = TensorDataset(X_train, y_train.float().unsqueeze(1))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    probe.train()
    for epoch in range(epochs):
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            outputs = probe(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
    return probe

def evaluate_position_probe(probe, X_test, y_test):
    """Evaluates probe using Mean Absolute Error (MAE) and R²."""
    probe.eval()
    with torch.no_grad():
        predictions = probe(X_test).squeeze(1)
        mae = torch.mean(torch.abs(predictions - y_test)).item()
        mse = torch.mean((predictions - y_test) ** 2).item()
        
        total_variance = torch.var(y_test).item()
        r2_score = 1 - (mse / total_variance) if total_variance > 0 else 0.0
        
    return mae, r2_score

def probe_single_model(model_dir: pathlib.Path, extracted_base_dir: pathlib.Path):
    # Relative path matching structure
    # data/models/{language}/{architecture}/{loss_terms}/{validation_data}/{trial_no}
    trial = model_dir.name
    split = model_dir.parent.name
    loss_terms = model_dir.parents[1].name
    architecture = model_dir.parents[2].name
    language = model_dir.parents[3].name
    
    cache_file = extracted_base_dir / language / architecture / loss_terms / split / trial / "states.pt"
    
    if not cache_file.exists():
        print(f"Error: Missing extracted state file at: {cache_file}")
        return None
        
    data = torch.load(cache_file, map_location="cpu")
    hidden_states = data["hidden_states"]  # (num_strings, seq_len, num_layers, d_model)
    last_indices = data["last_indices"]    # (num_strings)
    
    num_strings, seq_len, num_layers, d_model = hidden_states.shape
    
    all_X_by_layer = [[] for _ in range(num_layers)]
    all_y = []
    
    for i in range(num_strings):
        valid_length = last_indices[i].item() + 1
        for t in range(valid_length):
            all_y.append(t)
            for layer in range(num_layers):
                all_X_by_layer[layer].append(hidden_states[i, t, layer])
                
    y_tensor = torch.tensor(all_y, dtype=torch.float32)
    num_tokens = len(y_tensor)
    
    shuffled_indices = torch.randperm(num_tokens)
    split_idx = int(num_tokens * 0.8)
    train_idx = shuffled_indices[:split_idx]
    test_idx = shuffled_indices[split_idx:]
    
    y_train, y_test = y_tensor[train_idx], y_tensor[test_idx]
    
    results = {}
    for layer in range(num_layers):
        X_layer = torch.stack(all_X_by_layer[layer])
        X_train, X_test = X_layer[train_idx], X_layer[test_idx]
        
        probe = train_position_probe(X_train, y_train, input_dim=d_model)
        mae, r2 = evaluate_position_probe(probe, X_test, y_test)
        results[f"layer_{layer+1}"] = {"mae": mae, "r2": r2}
        
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    args = parser.parse_args()
    
    project_root = pathlib.Path(__file__).resolve().parents[3]
    extracted_base = project_root / "data" / "extracted_states"
    
    res = probe_single_model(pathlib.Path(args.model_dir), extracted_base)
    if res:
        print(json.dumps(res, indent=2))