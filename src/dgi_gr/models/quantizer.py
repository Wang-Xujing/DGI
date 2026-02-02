import torch
import torch.nn as nn
import torch.nn.functional as F

class GumbelQuantizerLayer(nn.Module):
    def __init__(self, input_dim, codebook_size, temperature=1.0):
        super().__init__()
        self.codebook_size = codebook_size
        self.temperature = temperature
        self.embedding = nn.Parameter(torch.randn(codebook_size, input_dim))
        self.scale = nn.Parameter(torch.tensor(30.0))

    def forward(self, x, hard=True):
        emb_norm = F.normalize(self.embedding, p=2, dim=-1)
        x_norm = F.normalize(x, p=2, dim=-1)
        cosine = torch.matmul(x_norm, emb_norm.t())
        logits = cosine * self.scale
        soft_one_hot = F.gumbel_softmax(logits, tau=self.temperature, hard=hard, dim=-1)
        quantized = torch.matmul(soft_one_hot, emb_norm)
        code_idx = torch.argmax(logits, dim=-1)
        avg_probs = F.softmax(logits, dim=-1).mean(dim=0)
        diversity_entropy = -torch.sum(avg_probs * torch.log(avg_probs + 1e-9))
        
        return quantized, code_idx, diversity_entropy

class RQVAE(nn.Module):
    def __init__(self, input_dim, codebook_sizes, commit_beta=0.25):
        super().__init__()
        self.layers = nn.ModuleList([
            GumbelQuantizerLayer(input_dim, size) for size in codebook_sizes
        ])
        self.commit_beta = commit_beta

    def forward(self, z_base):
        residual = z_base
        soft_vectors = []
        code_indices = []
        total_div_loss = 0.0
        total_rq_loss = 0.0
        
        for layer in self.layers:
            e_tilde, code_idx, div_entropy = layer(residual, hard=True)
            codebook_loss = F.mse_loss(e_tilde, residual.detach())
            commit_loss = F.mse_loss(residual, e_tilde.detach())
            
            total_rq_loss += codebook_loss + self.commit_beta * commit_loss
            total_div_loss -= div_entropy
            residual = residual - e_tilde
            
            soft_vectors.append(e_tilde)
            code_indices.append(code_idx)
            
        return soft_vectors, code_indices, total_rq_loss, total_div_loss