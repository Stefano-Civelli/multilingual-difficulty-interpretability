"""Helpers for loading TransformerLens models and extracting residual activations."""

from typing import Dict, List, Optional, Tuple

from collections import defaultdict
import torch
from tqdm import tqdm
from transformer_lens import HookedTransformer

from src.config import DEFAULT_MODEL_NAME


def load_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: str | None = None,
) -> HookedTransformer:
    """
    Load a HookedTransformer model from TransformerLens.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HookedTransformer.from_pretrained_no_processing(
        model_name, 
        device=device, 
        dtype="float16",
        trust_remote_code=True,
        )
    model.eval()
    print(f"Loaded model '{model_name}' with d_model={model.cfg.d_model}, n_layers={model.cfg.n_layers}")
    print(model.cfg.n_ctx)
    return model


def get_residual_activations(
    model: HookedTransformer,
    texts: List[str],
    batch_size: int = 5,
    device: str | None = None,
    apply_chat_template: bool = False,
    token_pos: int = -1,
) -> Dict[int, torch.Tensor]:
    """
    Compute residual stream activations for each text.

    Returns:
        A dict mapping layer index -> tensor of shape
        (num_examples, d_model), corresponding to the residual stream
        at that layer for the final token of each prompt.
    """
    if device is None:
        device = model.cfg.device

    tokenizer = model.tokenizer
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = 0  # fallback for models without explicit pad/eos

    assert tokenizer.padding_side == "right", "Tokenizer must pad on the right side."

    if apply_chat_template and tokenizer.chat_template is None:
        print(f"Warning: `apply_chat_template` was set to True, but model '{model.cfg.model_name}' "
                "has no `chat_template` defined. Falling back to raw text.")
        apply_chat_template = False

    if apply_chat_template:
        formatted_texts = []
        for text in texts:
            messages = [{"role": "user", "content": text}]
            try:
                templated = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except TypeError:
                templated = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                )
            formatted_texts.append(templated)
        prepend_bos = False
    else:
        formatted_texts = list(texts)
        prepend_bos = True


    print()
    print("="*40)
    print(f"Prompt example after formatting: {formatted_texts[0]}")
    print("="*40)
    print()

    activation_storage = defaultdict(list)

    # Create batches
    total_batches = (len(formatted_texts) + batch_size - 1) // batch_size
    iterator = tqdm(range(0, len(formatted_texts), batch_size), total=total_batches, desc="Processing Batches")

    for i in iterator:
        batch_texts = formatted_texts[i : i + batch_size]

        # Tokenize the current batch
        # Note: padding ensures all seqs in *this* batch are same length, 
        # but different batches may have different lengths. This is fine.
        tokens = model.to_tokens(
            batch_texts,
            prepend_bos=prepend_bos,
        ).to(device) # shape [batch_size, seq_len]


        seq_lengths = (tokens != pad_token_id).sum(dim=1)
        if token_pos >= 0:
            selected_token_pos = torch.full_like(seq_lengths, token_pos)
        else:
            selected_token_pos = seq_lengths + token_pos
        

        batch_indices = torch.arange(tokens.size(0), device=device)

        with torch.no_grad():
            # We only need to cache the residual streams ("resid_post") so we filter names to save memory/compute if possible
        
            _, cache = model.run_with_cache(
                tokens, 
                names_filter=lambda name: name.endswith("resid_post"), # because we are accessing only residual streams before each block
                clear_contexts = True,
            )

        # =====================
        # here we could do:
        # accum_resid, labels = cache.accumulated_resid(layer=model.cfg.n_layers-1, return_labels=True)
        # and than get the resids with accum_resid[layer] and it would be the same, so:
        # accum_resid[layer] == cache["resid_post", layer]
        # ====================

        # Extract activations for each layer
        for layer in range(model.cfg.n_layers):
            
            resid = cache["resid_post", layer] # [batch_size, seq_len, d_model]
            # The above internally gets translated to "blocks.{layer}.hook_resid_post"
            
            # Select the last non-padding token
            last_token_resid = resid[batch_indices, selected_token_pos] # [batch_size, d_model]

            
            # Store copy. 
            # move to cpu to save GPU memory if needed
            activation_storage[layer].append(last_token_resid.detach().cpu())

        # clear memory explicitly
        del cache, tokens, resid, last_token_resid
        torch.cuda.empty_cache()

    # Concatenate all batches into single tensors per layer
    final_activations: Dict[int, torch.Tensor] = {}
    
    for layer, batches in activation_storage.items():
        # Stack along dimension 0 (batch dimension)
        final_activations[layer] = torch.cat(batches, dim=0)

    return final_activations
