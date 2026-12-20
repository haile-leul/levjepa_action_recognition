import torch
import torch.nn as nn
import math


class AttentiveProbe(nn.Module):
    def __init__(self, embedding_dim = 1024, skip_connection=True):
        super().__init__()
        self.skip_connection = skip_connection
        self.query = nn.Parameter(torch.randn(embedding_dim))
        self.W_k = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.W_v = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def forward(self, patch): # patches: (B,H*W,D) No time dimension
        D = patch.shape[-1]
        weights = torch.softmax(self.W_k(patch) @ self.query / math.sqrt(D), dim=1).unsqueeze(-1) # (B,H*W,1)
        values = self.W_v(patch) # (B,H*W,D)
        if self.skip_connection:
            return torch.sum(weights * values, dim=1) + self.query.unsqueeze(0) #(B,D)
        return torch.sum(weights * values, dim=1) #(B,D)


class AttentiveProbeClassificationHead(nn.Module):
    def __init__(self, n_frames = 16, embedding_dim = 1024, mlp_dims = [512,174], dropout = 0.2, skip_connection = True): #####################
        super().__init__()
        self.n_frames = n_frames
        self.probe = AttentiveProbe(embedding_dim=embedding_dim) # skip_connection only applies to last_probe #####################
        
        pos = torch.arange(n_frames).unsqueeze(1)                              
        freq = 1.0 / (1000 ** (torch.arange(0, embedding_dim, 2) / embedding_dim))
        angles = pos * freq                                             
        pe = torch.zeros(n_frames, embedding_dim)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        self.register_buffer("pe", pe)
        self.pe_scale = nn.Parameter(torch.ones((1,))) #LeVJEPA outputs norm ~30 so we need a scale
        self.norm_attention = nn.LayerNorm(embedding_dim) #####################
        self.attention = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=4, batch_first=True)
        self.norm_last_probe = nn.LayerNorm(embedding_dim) #####################
        self.last_probe = AttentiveProbe(embedding_dim=embedding_dim, skip_connection=skip_connection)
        self.dropout = nn.Dropout(dropout) #####################
        mlp_dims = [embedding_dim] + mlp_dims
        self.mlp_down = nn.ModuleList( [nn.Linear(mlp_dims[i],mlp_dims[i+1]) for i in range(len(mlp_dims)-1)] ) 
        self.activation = nn.GELU()

    def forward(self, frames): #patches: (B,T,H,W,D)
        (B,T,H,W,D) = frames.shape
        frames = frames.reshape((B*T,H*W,D))
        probed_frames = self.probe(frames).reshape((B,T,D)) #(B*T,D) to (B,T,D)
        probed_frames = probed_frames + self.pe.unsqueeze(0) * self.pe_scale
        normed = self.norm_attention(probed_frames) #####################
        probed_frames = probed_frames + self.attention(normed, normed, normed)[0] #(B,T,D) #####################
        last_probed = self.last_probe(self.norm_last_probe(probed_frames)) #(B,D) #####################
        last_probed = self.mlp_down[0](self.dropout(last_probed)) #####################
        for layer in self.mlp_down[1:]:
            last_probed = self.activation(last_probed)
            last_probed = layer(self.dropout(last_probed)) #####################
        return last_probed
            
        



        

