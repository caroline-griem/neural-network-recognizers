# src/recognizers/neural_networks/extract_hidden_states.py

import argparse
import json
import pathlib
import torch
from typing import Optional

from recognizers.neural_networks.model_interface import RecognitionModelInterface
from recognizers.neural_networks.data import load_prepared_data_from_directory, load_vocabulary_data

def extract_states_for_directory(model_dir: pathlib.Path, device: torch.device):
    """Extracts hidden states from a single model directory natively and saves to mirrored path."""
    kwargs_file = model_dir / "kwargs.json"
    if not kwargs_file.exists():
        raise FileNotFoundError(f"Could not find kwargs.json at {kwargs_file}")
        
    with open(kwargs_file, "r") as f:
        config = json.load(f)
        
    if config.get("architecture") != "transformer":
        return

    model_interface = RecognitionModelInterface()
    
    # Path parsing: expect "data/models/{language}/{architecture}/{objective}/{split}/{trial}"
    parts = list(model_dir.parts)
    try:
        models_idx = parts.index("models")
        sub_path = pathlib.Path(*parts[models_idx + 1:])
        task_name = parts[models_idx + 1]
        validation_set_name = parts[models_idx + 4]
    except (ValueError, IndexError):
        task_name = model_dir.parents[3].name 
        validation_set_name = model_dir.parent.name
        sub_path = pathlib.Path(task_name) / model_dir.parents[2].name / model_dir.parents[1].name / validation_set_name / model_dir.name

    output_path = pathlib.Path("data") / "extracted_states" / sub_path / "states.pt"
    print(f"-> Processing: {model_dir}")
    print(f"-> Target save location: {output_path}")

    task_dir = pathlib.Path.cwd() / "data" / "languages" / task_name

    args = argparse.Namespace()
    for key, value in config.items():
        setattr(args, key, value)
    args.training_data = task_dir
    args.validation_data = validation_set_name
    args.device = device.type
    
    vocabulary_data = load_vocabulary_data(args, None)
    
    model_kwargs = model_interface.get_kwargs(args, vocabulary_data)
    
    model_interface.bos_index = model_kwargs['bos_index']
    model_interface.uses_bos = model_interface.bos_index is not None
    model_interface.eos_index = model_kwargs['eos_index']
    model_interface.uses_eos = model_interface.eos_index is not None
    model_interface.use_language_modeling_head = model_kwargs['use_language_modeling_head']
    model_interface.use_next_symbols_head = model_kwargs['use_next_symbols_head']
    
    if model_interface.use_language_modeling_head:
        model_interface.output_padding_index = model_kwargs['output_vocabulary_size']
    else:
        model_interface.output_padding_index = None
        
    if model_interface.use_next_symbols_head:
        model_interface.output_vocabulary_size = model_kwargs['output_vocabulary_size']
    else:
        model_interface.output_vocabulary_size = None

    model = model_interface.construct_model(**model_kwargs)
    
    checkpoint_file = model_dir / "parameters" / "main.pt"
    if not checkpoint_file.exists():
        checkpoint_file = model_dir / "model.pt"
    if not checkpoint_file.exists():
        checkpoints = list(model_dir.glob("**/*.pt"))
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoint found in {model_dir}")
        checkpoint_file = checkpoints[0]
        
    checkpoint_data = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    
    state_dict = checkpoint_data.get("model", checkpoint_data) if isinstance(checkpoint_data, dict) else checkpoint_data
    model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval()

    core_module = None
    for name, module in model.named_modules():
        if module.__class__.__name__ in ('UnidirectionalTransformerEncoderLayers', 
                                         'RoPETransformerEncoderLayers', 
                                         'ALiBiTransformerEncoderLayers', 
                                         'TransformerXLEncoderLayers'):
            core_module = module
            break
            
    if core_module is None:
        raise RuntimeError("Could not isolate core Transformer layer module sub-structure.")

    captured_states = []
    def make_hook(layer_idx):
        def hook(module, input_tensor, output_tensor):
            captured_states.append((layer_idx, output_tensor.detach().cpu()))
        return hook

    hooks = []
    for idx, layer in enumerate(core_module.layers.layers):
        h = layer.register_forward_hook(make_hook(idx + 1))
        hooks.append(h)

    dataset_dir = task_dir / "datasets" / validation_set_name
    dataset_pairs = load_prepared_data_from_directory(dataset_dir, model_interface)
    
    model_interface.on_before_process_pairs(
        saver=argparse.Namespace(kwargs=model_kwargs, model=model), 
        datasets=[dataset_pairs]
    )
    
    model_input, (labels, *_) = model_interface.prepare_batch(dataset_pairs, device)
    
    with torch.no_grad():
        _ = model_interface.get_logits(model, model_input)

    for h in hooks:
        h.remove()

    num_strings = len(dataset_pairs)
    num_layers = config["num_layers"]
    seq_len = model_input.input_sequence.size(1)
    d_model = config["d_model"]

    collated_hidden_states = torch.zeros(num_strings, seq_len, num_layers, d_model)
    for layer_idx, tensor_data in captured_states:
        collated_hidden_states[:, :, layer_idx - 1, :] = tensor_data

    output_package = {
        "hidden_states": collated_hidden_states,
        "labels": labels.cpu(),
        "last_indices": model_input.last_index.cpu(),
        "config": config
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_package, output_path)
    print(f"✓ Done saving to {output_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extract_states_for_directory(pathlib.Path(args.model_dir), device)