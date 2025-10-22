"""
Qwen Embedding Adapter
Qwen 嵌入适配器 - 将 Qwen3 嵌入维度投影到 SDXL 兼容维度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QwenEmbeddingAdapter(nn.Module):
    """
    Adapter layer to project Qwen3 embeddings to SDXL-compatible dimensions
    将 Qwen3 嵌入维度投影到 SDXL 兼容维度
    - Text embeddings: 1024 -> 2048 (for encoder_hidden_states)
    - Pooled embeddings: 1024 -> 1280 (for text_embeds in added_cond_kwargs)
    """
    def __init__(self, qwen_dim=1024, sdxl_text_dim=2048, sdxl_pooled_dim=1280):
        super().__init__()
        self.qwen_dim = qwen_dim
        self.sdxl_text_dim = sdxl_text_dim
        self.sdxl_pooled_dim = sdxl_pooled_dim
        
        # Text embeddings projection (for encoder_hidden_states)
        self.text_projection_A = nn.Linear(qwen_dim, qwen_dim*2)
        self.text_projection_B = nn.Linear(qwen_dim*2, sdxl_text_dim)
        self.text_layer_norm = nn.LayerNorm(sdxl_text_dim)
        self.text_activation = nn.GELU()
        
        # Pooled embeddings MLP (for text_embeds in added_cond_kwargs)
        self.pooled_mlp = nn.Sequential(
            nn.Linear(qwen_dim, qwen_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(qwen_dim * 2, sdxl_pooled_dim),
            nn.LayerNorm(sdxl_pooled_dim)
        )
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights for better training stability"""
        # Text projection initialization
        nn.init.xavier_uniform_(self.text_projection_A.weight)
        nn.init.zeros_(self.text_projection_A.bias)
        nn.init.xavier_uniform_(self.text_projection_B.weight)
        nn.init.zeros_(self.text_projection_B.bias)
        
        # Pooled MLP initialization
        for module in self.pooled_mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        
    def forward_text_embeddings(self, qwen_embeddings):
        """
        Project text embeddings for encoder_hidden_states
        Args:
            qwen_embeddings: tensor of shape [batch_size, seq_len, 1024]
        Returns:
            text_embeddings: tensor of shape [batch_size, seq_len, 2048]
        """
        projected = self.text_projection_A(qwen_embeddings)
        projected = self.text_activation(projected)
        projected = self.text_projection_B(projected)
        return self.text_layer_norm(projected)
    
    def forward_pooled_embeddings(self, qwen_embeddings):
        """
        Project pooled embeddings for text_embeds (using MLP)
        Args:
            qwen_embeddings: tensor of shape [batch_size, 1024]
        Returns:
            pooled_embeddings: tensor of shape [batch_size, 1280]
        """
        return self.pooled_mlp(qwen_embeddings)
    
    def forward(self, text_embeddings, pooled_embeddings):
        """
        Forward pass for both text and pooled embeddings
        Args:
            text_embeddings: tensor of shape [batch_size, seq_len, 1024]
            pooled_embeddings: tensor of shape [batch_size, 1024]
        Returns:
            tuple: (projected_text_embeddings, projected_pooled_embeddings)
        """
        projected_text = self.forward_text_embeddings(text_embeddings)
        projected_pooled = self.forward_pooled_embeddings(pooled_embeddings)
        return projected_text, projected_pooled
