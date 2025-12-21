import torch
from torch import nn
import torch.nn.functional as F
from dataclasses import dataclass


def norm_logits(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """Normalize 2D logits [bs, vocab] with temperature.
    - temperature == 0 → one-hot on argmax
    - temperature  > 0 → softmax(logits / temperature)
    """
    if (temperature == 0.0).all():
        return F.one_hot(logits.argmax(dim=-1), num_classes=logits.size(-1)).to(logits.dtype)
    elif (temperature != 0.0).all():
        return torch.softmax(logits / temperature.unsqueeze(dim=1), dim=-1).to(logits.dtype)
    else:
        raise ValueError(f"temperature: {temperature.tolist()}. Currently temperature should be all 0 or all non-zero.")

class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor, top_ks: torch.Tensor = None, top_ps: torch.Tensor = None, generated_tokens: list = None, frequency_penalties: torch.Tensor = None, presence_penalties: torch.Tensor = None):
        # Apply repetition penalties first
        if generated_tokens is not None and (frequency_penalties is not None or presence_penalties is not None):
            logits = self.apply_penalties(logits, generated_tokens, frequency_penalties, presence_penalties)
        
        if top_ks is not None or top_ps is not None:
            logits = self.apply_top_k_top_p(logits, top_ks, top_ps)

        if (temperatures == 0).all():
            return self.greedy(logits, temperatures)
        elif (temperatures != 0).all():
            return self.sample(logits, temperatures)
        else:
            raise ValueError(f"temperatures: {temperatures.tolist()}. Currently temperatures should be all 0 or all non-zero.")
    
    def apply_top_k_top_p(self, logits: torch.Tensor, top_ks: torch.Tensor, top_ps: torch.Tensor):
        # Clone logits to avoid inplace modification issues in inference mode
        logits = logits.clone()
        
        # Apply top-k
        if top_ks is not None and (top_ks != -1).any():
            # If top_ks is scalar or 1D matching batch size
            if top_ks.dim() == 0:
                k_val = top_ks.item()
                if k_val > 0:
                    top_k_vals, _ = torch.topk(logits, k_val, dim=-1)
                    min_top_k = top_k_vals[..., -1].unsqueeze(-1)
                    logits = torch.where(logits < min_top_k, torch.tensor(float('-inf'), device=logits.device, dtype=logits.dtype), logits)
            else:
                # Per-sample top_k
                for i in range(logits.size(0)):
                    k = int(top_ks[i].item())
                    if k > 0 and k < logits.size(-1):
                        val, _ = torch.topk(logits[i], k)
                        min_val = val[-1]
                        logits[i] = torch.where(logits[i] < min_val, torch.tensor(float('-inf'), device=logits.device, dtype=logits.dtype), logits[i])

        # Apply top-p
        if top_ps is not None and (top_ps < 1.0).any():
            # Sort logits
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(probs, dim=-1)
            
            # Remove tokens with cumulative probability above the threshold
            # Shift the indices to the right to keep also the first token above the threshold
            sorted_indices_to_remove = cumulative_probs > top_ps.unsqueeze(-1)
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            # Scatter sorted tensors to original indexing
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits = logits.masked_fill(indices_to_remove, float('-inf'))
            
        return logits
    
    def apply_penalties(self, logits: torch.Tensor, generated_tokens: list, frequency_penalties: torch.Tensor, presence_penalties: torch.Tensor):
        """
        Apply frequency and presence penalties to discourage repetition.
        
        frequency_penalty: Penalize tokens based on how many times they appear (linear)
        presence_penalty: Penalize tokens that have appeared at least once (binary)
        """
        # Clone logits to avoid inplace modification issues
        logits = logits.clone()
        
        batch_size = logits.size(0)
        vocab_size = logits.size(1)
        
        for i in range(batch_size):
            if i < len(generated_tokens):
                tokens = generated_tokens[i]
                if len(tokens) > 0:
                    # Count token frequencies
                    token_counts = {}
                    for token_id in tokens:
                        token_counts[token_id] = token_counts.get(token_id, 0) + 1
                    
                    # Apply penalties
                    for token_id, count in token_counts.items():
                        if token_id < vocab_size:
                            penalty = 0.0
                            if frequency_penalties is not None:
                                penalty += count * frequency_penalties[i].item()
                            if presence_penalties is not None:
                                penalty += presence_penalties[i].item()
                            logits[i, token_id] -= penalty
        
        return logits

    @torch.compile
    def sample(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens

    def greedy(self, logits: torch.Tensor, temperatures: torch.Tensor):
        return logits.argmax(dim=-1)
    


@dataclass
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    top_k: int = -1
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0

    def __post_init__(self):
        pass
        # assert self.temperature > 1e-10, "greedy sampling is not permitted"
