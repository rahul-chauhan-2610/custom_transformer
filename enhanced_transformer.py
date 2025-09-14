import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import json
import os
from typing import Optional, Tuple
import numpy as np

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization - faster than LayerNorm"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding - better than sinusoidal embeddings"""
    def __init__(self, dim, max_position_embeddings=2048, base=10000):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        
        # Compute the inverse frequencies
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, seq_len=None):
        if seq_len is None:
            seq_len = x.shape[-2]
        
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        
        cos = emb.cos()
        sin = emb.sin()
        return cos, sin

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary position embedding to query and key tensors."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class SwiGLU(nn.Module):
    """SwiGLU activation function - better than ReLU for language models"""
    def __init__(self, dim):
        super().__init__()
        self.w1 = nn.Linear(dim, dim * 2, bias=False)
        self.w2 = nn.Linear(dim * 2, dim, bias=False)  # Fixed: input should be dim * 2
        self.w3 = nn.Linear(dim, dim * 2, bias=False)

    def forward(self, x):
        x1 = self.w1(x)
        x2 = self.w3(x)
        hidden = F.silu(x1) * x2  # SwiGLU activation
        return self.w2(hidden)

class MultiQueryAttention(nn.Module):
    """Multi-Query Attention - shared K,V heads for efficiency"""
    def __init__(self, dim, n_heads, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        
        # Ensure head_dim is divisible
        assert dim % n_heads == 0, f"dim ({dim}) must be divisible by n_heads ({n_heads})"
        self.head_dim = dim // n_heads
        self.dropout = dropout
        
        # Multi-query: multiple Q heads, single K,V head
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        
        self.dropout_layer = nn.Dropout(dropout)
        self.rotary_emb = RotaryEmbedding(self.head_dim)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, 1, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, 1, self.head_dim).transpose(1, 2)
        
        # Apply rotary embeddings
        cos, sin = self.rotary_emb(x, seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        # Expand K,V to match Q heads
        k = k.expand(-1, self.n_heads, -1, -1)
        v = v.expand(-1, self.n_heads, -1, -1)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
            
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout_layer(attn_weights)
        
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dim)
        
        return self.o_proj(out)

class TransformerBlock(nn.Module):
    """Enhanced Transformer block with improvements"""
    def __init__(self, dim, n_heads, dropout=0.1):
        super().__init__()
        self.attention = MultiQueryAttention(dim, n_heads, dropout)
        self.feed_forward = SwiGLU(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Pre-norm residual connections
        x = x + self.dropout(self.attention(self.norm1(x), mask))
        x = x + self.dropout(self.feed_forward(self.norm2(x)))
        return x

class EnhancedTransformer(nn.Module):
    """Enhanced Transformer Language Model with improvements over vanilla transformer"""
    
    def __init__(self, vocab_size, dim, n_layers, n_heads, max_seq_len=512, dropout=0.1):
        super().__init__()
        
        # Validate parameters
        assert vocab_size > 0, "vocab_size must be positive"
        assert dim > 0, "dim must be positive"
        assert n_layers > 0, "n_layers must be positive"
        assert n_heads > 0, "n_heads must be positive"
        assert dim % n_heads == 0, f"dim ({dim}) must be divisible by n_heads ({n_heads})"
        assert max_seq_len > 0, "max_seq_len must be positive"
        
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, dim)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, n_heads, dropout) for _ in range(n_layers)
        ])
        
        # Final norm and output projection
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        
        # Tie embeddings
        self.lm_head.weight = self.token_embedding.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, input_ids, targets=None):
        batch_size, seq_len = input_ids.shape
        
        # Token embeddings
        x = self.token_embedding(input_ids)
        
        # Create causal mask
        mask = torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device))
        mask = mask.view(1, 1, seq_len, seq_len)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, mask)
        
        # Final norm and projection
        x = self.norm(x)
        logits = self.lm_head(x)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size), 
                targets.view(-1), 
                ignore_index=-1
            )
        
        return logits, loss
    
    def generate(self, input_ids, max_new_tokens=50, temperature=1.0, top_k=None):
        """Generate text using the model"""
        self.eval()
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Crop to max sequence length
                input_ids_cond = input_ids[:, -self.max_seq_len:]
                
                # Forward pass
                logits, _ = self(input_ids_cond)
                logits = logits[:, -1, :] / temperature
                
                # Apply top-k filtering
                if top_k is not None:
                    v, _ = torch.topk(logits, top_k)
                    logits[logits < v[:, [-1]]] = float('-inf')
                
                # Sample next token
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to sequence
                input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids
    
    def get_num_params(self):
        """Get number of parameters in the model"""
        return sum(p.numel() for p in self.parameters())
    
    def save_pretrained(self, save_dir):
        """Save model parameters and config"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Save model state dict
        torch.save(self.state_dict(), os.path.join(save_dir, 'model.pt'))
        
        # Save config
        config = {
            'vocab_size': self.vocab_size,
            'dim': self.dim,
            'n_layers': self.n_layers,
            'n_heads': self.n_heads,
            'max_seq_len': self.max_seq_len,
            'dropout': self.dropout
        }
        
        with open(os.path.join(save_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
    
    @classmethod
    def from_pretrained(cls, save_dir):
        """Load model from saved parameters"""
        # Load config
        with open(os.path.join(save_dir, 'config.json'), 'r') as f:
            config = json.load(f)
        
        # Create model
        model = cls(**config)
        
        # Load state dict
        state_dict = torch.load(os.path.join(save_dir, 'model.pt'), map_location='cpu')
        model.load_state_dict(state_dict)
        
        return model

class EnhancedTrainer:
    """Training utilities with improvements"""
    
    def __init__(self, model, device='cpu'):
        self.model = model
        self.device = device
        self.model.to(device)
        
    def train_step(self, batch, optimizer, grad_clip=1.0):
        """Single training step with gradient clipping"""
        self.model.train()
        
        input_ids, targets = batch
        input_ids = input_ids.to(self.device)
        targets = targets.to(self.device)
        
        # Forward pass
        logits, loss = self.model(input_ids, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
        
        optimizer.step()
        
        return loss.item()
    
    def create_optimizer(self, learning_rate=1e-3, weight_decay=0.01):
        """Create AdamW optimizer with weight decay"""
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.95)
        )
    
    def create_scheduler(self, optimizer, max_steps, warmup_steps=100):
        """Create cosine annealing scheduler with warmup"""
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            else:
                progress = (step - warmup_steps) / (max_steps - warmup_steps)
                return 0.5 * (1 + math.cos(math.pi * progress))
        
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# Simple tokenizer for character-level modeling
class SimpleTokenizer:
    def __init__(self, text=None):
        if text:
            self.chars = sorted(list(set(text)))
        else:
            self.chars = []
        self.vocab_size = len(self.chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.chars)}
    
    def encode(self, text):
        return [self.char_to_idx.get(ch, 0) for ch in text]
    
    def decode(self, tokens):
        return ''.join([self.idx_to_char.get(token, '') for token in tokens])
    
    def save(self, path):
        with open(path, 'w') as f:
            json.dump({
                'chars': self.chars,
                'char_to_idx': self.char_to_idx,
                'idx_to_char': {str(k): v for k, v in self.idx_to_char.items()}
            }, f)
    
    @classmethod
    def load(cls, path):
        with open(path, 'r') as f:
            data = json.load(f)
        
        tokenizer = cls()
        tokenizer.chars = data['chars']
        tokenizer.char_to_idx = data['char_to_idx']
        tokenizer.idx_to_char = {int(k): v for k, v in data['idx_to_char'].items()}
        tokenizer.vocab_size = len(tokenizer.chars)
        return tokenizer

def create_training_data(text, tokenizer, seq_len=20):
    """Create training data from text"""
    tokens = tokenizer.encode(text)
    
    inputs = []
    targets = []
    
    for i in range(0, len(tokens) - seq_len, seq_len // 2):
        input_seq = tokens[i:i + seq_len]
        target_seq = tokens[i + 1:i + seq_len + 1]
        
        if len(input_seq) == seq_len and len(target_seq) == seq_len:
            inputs.append(input_seq)
            targets.append(target_seq)
    
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long)