import torch
import torch.nn as nn
import torch.nn.functional as F

class PrjLayer(nn.Module):
    def __init__(self, emb_dims, prj_dim):
        super().__init__()
        self.emb_dims = emb_dims
        self.n_emb = len(emb_dims)
        self.prj_dim = prj_dim

        self.emb_cdims = [0]
        cuml_dim=0
        self.projections=[]

        for e_dim in emb_dims:
            cuml_dim+=e_dim
            self.emb_cdims.append(cuml_dim)
            self.projections.append(nn.Sequential(nn.LayerNorm(e_dim), nn.Linear(e_dim, prj_dim, bias=False)))

        self.projections = nn.ModuleList(self.projections)
        

    def forward(self, embs): # (B,emb)
        projected=[]
        for i in range(self.n_emb):
            projected.append(self.projections[i](embs[:,self.emb_cdims[i]:self.emb_cdims[i+1]]))

        return torch.stack(projected, dim=0).permute(1, 0, 2).contiguous()
    

class AttnLayer(nn.Module):
    def __init__(self, emb_dims, prj_dim):
        super().__init__()
        self.n_emb = len(emb_dims)
        self.prj_dim = prj_dim

    def forward(self, projected): # (B, E, D)

        um, others = projected[:,[0,4]], projected[:, list(range(1,4))+list(range(5,self.n_emb))]

        attn_um = F.softmax(torch.matmul(um, others.transpose(1,2)) / self.prj_dim**0.5, dim=-1)
        um_out = torch.matmul(attn_um, others)

        return torch.cat([um, um_out], dim=1)

class FinalDNN(nn.Module):
    def __init__(self, dnn_dims, dense_dim, emb_dims, prj_dim):
        super().__init__()

        self.dense_dim = dense_dim
        self.emb_dims = emb_dims
        self.prj_dim = prj_dim
        
        self.last_dim = 4 * self.prj_dim # Attn
        # self.last_dim = len(self.emb_dims) * self.prj_dim # Only DNN
        
        self.dnn_dims = [self.dense_dim + self.last_dim] +dnn_dims

        self.prj_layer = PrjLayer(self.emb_dims, self.prj_dim)
        self.attn_layer = AttnLayer(self.emb_dims, self.prj_dim)
        
        self.dnn_layers = []
        for i in range(len(self.dnn_dims)-1):
            self.dnn_layers.append(nn.Linear(self.dnn_dims[i], self.dnn_dims[i+1]))
            self.dnn_layers.append(nn.BatchNorm1d(self.dnn_dims[i+1]))
        self.dnn_layers.append(nn.Linear(self.dnn_dims[-1],1))
        self.dnn_layers.append(nn.Sigmoid())
        self.dnn_layers = nn.Sequential(*self.dnn_layers)


    def forward(self, x):
        dense, embs = x[:, :self.dense_dim], x[:, self.dense_dim:]
        embs = self.prj_layer(embs)
        embs = self.attn_layer(embs)
        x_dnn = torch.cat([dense, embs.reshape(-1, self.last_dim)], dim=-1)
        return self.dnn_layers(x_dnn)


