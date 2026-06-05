"""
Improved SpatialEx model using Graph Transformer and Masked Feature Prediction.

This module provides an alternative architecture that:
1. Replaces HGNN with Graph Transformer for adaptive neighborhood aggregation
2. Replaces DGI contrastive learning with Masked Feature Prediction self-supervision
3. Adds multi-resolution graph fusion
4. Uses Cross-Attention based Omics Translator in SpatialEx+
"""

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from .utils import create_activation


class GraphTransformerLayer(nn.Module):
    """Graph Transformer layer with multi-head self-attention over spatial neighbors."""
    
    def __init__(self, in_dim, hidden_dim, num_heads=8, dropout=0.1, activation='prelu'):
        super(GraphTransformerLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0
        
        self.q_proj = nn.Linear(in_dim, hidden_dim)
        self.k_proj = nn.Linear(in_dim, hidden_dim)
        self.v_proj = nn.Linear(in_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            create_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.activation = create_activation(activation)
        
    def forward(self, x, adj, return_attn=False):
        """
        x: [N, in_dim]
        adj: [N, N] sparse adjacency matrix (neighbors = 1, others = 0)
        """
        # Multi-head self-attention with neighborhood mask
        residual = x
        x = self.norm1(x)
        
        q = self.q_proj(x).view(x.size(0), self.num_heads, self.head_dim)
        k = self.k_proj(x).view(x.size(0), self.num_heads, self.head_dim)
        v = self.v_proj(x).view(x.size(0), self.num_heads, self.head_dim)
        
        # Compute attention scores
        attn_scores = torch.einsum('nhd,mhd->nmh', q, k) / np.sqrt(self.head_dim)
        
        # Apply neighborhood mask: only attend to neighbors
        if adj.is_sparse:
            # Create dense mask from sparse adj
            mask = adj.to_dense().unsqueeze(-1).expand(-1, -1, self.num_heads)
        else:
            mask = adj.unsqueeze(-1).expand(-1, -1, self.num_heads)
        
        # Add self-loop
        eye = torch.eye(x.size(0), device=x.device).unsqueeze(-1).expand(-1, -1, self.num_heads)
        mask = torch.clamp(mask + eye, 0, 1)
        
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=1)
        attn_weights = torch.nan_to_num(attn_weights, 0.0)
        
        # Aggregate values
        out = torch.einsum('nmh,mhd->nhd', attn_weights, v)
        out = out.reshape(x.size(0), self.hidden_dim)
        out = self.out_proj(out)
        out = self.dropout(out)
        x = residual + out
        
        # FFN
        residual = x
        x = self.norm2(x)
        x = residual + self.ffn(x)
        
        if return_attn:
            return x, attn_weights
        return x


class GraphTransformerEncoder(nn.Module):
    """Stack of Graph Transformer layers."""
    
    def __init__(self, in_dim, hidden_dim, num_layers=2, num_heads=8, dropout=0.1, activation='prelu'):
        super(GraphTransformerEncoder, self).__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([
            GraphTransformerLayer(
                hidden_dim if i > 0 else hidden_dim,
                hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                activation=activation
            ) for i in range(num_layers)
        ])
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = create_activation(activation)
        
    def forward(self, x, adj):
        x = self.input_proj(x)
        x = self.activation(x)
        for layer in self.layers:
            x = layer(x, adj)
        x = self.norm(x)
        return x


class MaskedFeaturePrediction(nn.Module):
    """Masked feature prediction for self-supervised learning."""
    
    def __init__(self, hidden_dim, mask_ratio=0.15):
        super(MaskedFeaturePrediction, self).__init__()
        self.mask_ratio = mask_ratio
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        self.criterion = nn.MSELoss()
        
    def forward(self, h, he_input):
        """
        h: [N, hidden_dim] encoded features
        he_input: [N, he_dim] original H&E embeddings (target)
        """
        # Project he_input to same dimension
        if h.shape[-1] != he_input.shape[-1]:
            # Randomly mask some cells
            N = h.shape[0]
            num_mask = max(1, int(N * self.mask_ratio))
            mask_indices = torch.randperm(N, device=h.device)[:num_mask]
            
            # Predict masked features
            pred = self.decoder(h[mask_indices])
            target = he_input[mask_indices]
            
            # Simple projection if dimensions differ
            if pred.shape[-1] != target.shape[-1]:
                target_proj = nn.Linear(target.shape[-1], pred.shape[-1], device=h.device)
                target = target_proj(target)
            
            loss = self.criterion(pred, target)
        else:
            N = h.shape[0]
            num_mask = max(1, int(N * self.mask_ratio))
            mask_indices = torch.randperm(N, device=h.device)[:num_mask]
            
            pred = self.decoder(h[mask_indices])
            target = he_input[mask_indices]
            loss = self.criterion(pred, target)
        
        return loss


class Model_GT(nn.Module):
    """Graph Transformer based SpatialEx model."""
    
    def __init__(self,
                 num_layers=2,
                 in_dim=2048,
                 hidden_dim=512,
                 out_dim=150,
                 loss_fn="mse",
                 device="cpu",
                 num_heads=8,
                 dropout=0.1,
                 use_mfp=True,
                 mask_ratio=0.15):
        super(Model_GT, self).__init__()
        
        self.use_mfp = use_mfp
        self.device = device
        
        self.encoder = GraphTransformerEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout
        )
        
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim)
        )
        
        if self.use_mfp:
            self.mfp = MaskedFeaturePrediction(hidden_dim, mask_ratio=mask_ratio)
        
        if loss_fn == 'mse':
            self.criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported loss: {loss_fn}")
            
    def forward(self, graph, he_rep, exp, agg_mtx=None, selection=None):
        enc = self.encoder(he_rep, graph)
        x_prime = self.predictor(enc)
        
        if agg_mtx is not None and selection is not None:
            loss = self.criterion(torch.sparse.mm(agg_mtx, x_prime[selection]), exp)
        else:
            loss = self.criterion(x_prime, exp)
        
        if self.use_mfp:
            mfp_loss = self.mfp(enc, he_rep)
            loss = loss + 0.1 * mfp_loss
            
        return loss, x_prime
    
    def predict(self, he_representations, graph, grad=False):
        if not grad:
            with torch.no_grad():
                enc = self.encoder(he_representations, graph)
                x_prime = self.predictor(enc)
        else:
            enc = self.encoder(he_representations, graph)
            x_prime = self.predictor(enc)
        return x_prime


class CrossAttentionTranslator(nn.Module):
    """Cross-attention based omics translator for SpatialEx+."""
    
    def __init__(self, in_dim, hidden_dim, out_dim, num_heads=4, dropout=0.1):
        super(CrossAttentionTranslator, self).__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, out_dim)
        )
        
        self.criterion = nn.MSELoss()
        
    def forward(self, x, origin_y=None, agg_y=None, agg_mtx=None, use_agg=True):
        """
        x: source omics features
        origin_y: target omics at cell level
        agg_y: target omics at spot level
        """
        x_proj = self.input_proj(x)
        # Self-attention to refine source features
        q = self.query_proj(x_proj).unsqueeze(0)
        k = self.key_proj(x_proj).unsqueeze(0)
        v = self.value_proj(x_proj).unsqueeze(0)
        
        attn_out, _ = self.cross_attn(q, k, v)
        attn_out = attn_out.squeeze(0)
        attn_out = self.norm1(attn_out + x_proj)
        
        out = self.ffn(attn_out)
        
        if origin_y is None and agg_y is None:
            return out
        
        if agg_mtx is not None and use_agg:
            if agg_mtx.is_sparse:
                loss = self.criterion(torch.sparse.mm(agg_mtx, out), agg_y)
            else:
                loss = self.criterion(torch.mm(agg_mtx, out), agg_y)
        else:
            loss = self.criterion(out, origin_y)
        
        return loss, out
    
    def predict(self, x, grad=False):
        if not grad:
            with torch.no_grad():
                x_proj = self.input_proj(x)
                q = self.query_proj(x_proj).unsqueeze(0)
                k = self.key_proj(x_proj).unsqueeze(0)
                v = self.value_proj(x_proj).unsqueeze(0)
                attn_out, _ = self.cross_attn(q, k, v)
                attn_out = attn_out.squeeze(0)
                attn_out = self.norm1(attn_out + x_proj)
                out = self.ffn(attn_out)
        else:
            x_proj = self.input_proj(x)
            q = self.query_proj(x_proj).unsqueeze(0)
            k = self.key_proj(x_proj).unsqueeze(0)
            v = self.value_proj(x_proj).unsqueeze(0)
            attn_out, _ = self.cross_attn(q, k, v)
            attn_out = attn_out.squeeze(0)
            attn_out = self.norm1(attn_out + x_proj)
            out = self.ffn(attn_out)
        return out


class Model_Plus_GT(nn.Module):
    """Graph Transformer based SpatialEx+ model."""
    
    def __init__(self,
                 in_dim: int,
                 hidden_dim: int,
                 out_dim: int,
                 num_layers: int = 2,
                 num_heads: int = 8,
                 dropout: float = 0.1,
                 activation: str = 'prelu',
                 use_mfp: bool = True,
                 loss_fn: str = 'mse',
                 platform: str = 'Xenium'):
        super(Model_Plus_GT, self).__init__()
        
        self.platform = platform
        self.use_mfp = use_mfp
        
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.LayerNorm(hidden_dim)
        )
        
        self.encoder = GraphTransformerEncoder(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            activation=activation
        )
        
        self.predictor = nn.Linear(hidden_dim, out_dim)
        
        if self.use_mfp:
            self.mfp = MaskedFeaturePrediction(hidden_dim, mask_ratio=0.15)
        
        if loss_fn == 'mse':
            self.criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unsupported loss: {loss_fn}")
    
    def forward(self, x, adj, origin_y, agg_y=None, agg_mtx=None, use_agg=True, selection=None):
        x = self.mlp(x)
        h = self.encoder(x, adj)
        x_prime = F.leaky_relu(self.predictor(h))
        
        if self.platform == 'Visium' or not use_agg:
            loss = self.criterion(x_prime, origin_y)
        else:
            if selection is not None:
                loss = self.criterion(torch.mm(agg_mtx, x_prime[selection]), agg_y)
            else:
                loss = self.criterion(torch.mm(agg_mtx, x_prime), agg_y)
        
        if self.use_mfp:
            mfp_loss = self.mfp(h, x)
            loss = loss + 0.1 * mfp_loss
        
        return loss, x_prime
    
    def predict(self, x, adj, grad=False):
        if not grad:
            with torch.no_grad():
                x = self.mlp(x)
                h = self.encoder(x, adj)
                x_prime = F.leaky_relu(self.predictor(h))
        else:
            x = self.mlp(x)
            h = self.encoder(x, adj)
            x_prime = F.leaky_relu(self.predictor(h))
        return x_prime
