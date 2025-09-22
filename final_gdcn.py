import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from final_dnn import PrjLayer


class CrossNetLayer(nn.Module):
    def __init__(self, input_dim):
        super(CrossNetLayer, self).__init__()
        self.weight = nn.Linear(input_dim, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(input_dim))
    
    def forward(self, X_0, X_i):
        return self.weight(X_i) * X_0 + self.bias
    
class GateLayer(nn.Module): # GDCN
    def __init__(self, dim):
        super().__init__()
        self.dim=dim
        self.cross=nn.Linear(dim,dim)
        self.gate=nn.Sequential(
            nn.Linear(dim,dim,bias=False),
            nn.Sigmoid()
        )

    def forward(self, c_0, c_l):
        cross=c_0.mul(self.cross(c_l))
        info=self.gate(c_l)
        return cross.mul(info)+c_l

class CrossNet(nn.Module):
    def __init__(self, input_dim,num_layers=3):
        super(CrossNet, self).__init__()
        self.num_layers = num_layers
        self.crossnet = nn.ModuleList(
            # CrossNetLayer(input_dim) for _ in range(self.num_layers))
            GateLayer(input_dim) for _ in range(self.num_layers))
            
        
    def forward(self, X_0):
        X_i = X_0
        for i in range(self.num_layers):
            X_i = X_i + self.crossnet[i](X_0, X_i)
        return X_i
    
class DNNLayer(nn.Module):
    def __init__(self, input_dim, hidden_dims ,dropout=0.25):
        super(DNNLayer, self).__init__()
        layers=[]
        self.hidden_dims=[input_dim] + hidden_dims
        # bn_idx=len(self.hidden_dims)%2
        for ith in range(1,len(self.hidden_dims)):
            i,o=self.hidden_dims[ith-1],self.hidden_dims[ith]             
            layers.append( nn.Linear(i,o))
            layers.append(nn.ReLU())
            if ith%2: layers.append(nn.Dropout(dropout))


        self.layers=nn.Sequential(*layers)

    def forward(self, inputs):

        return self.layers(inputs)



class FinalGDCN(nn.Module):
    def __init__(self, params):
        super().__init__()
        
        # DENSE FEATURES IN FRONT

        # self.input_dim = init_dim
        self.dense_dim = params['init_dim'] - sum(params['emb_dims'])
        self.input_dim = self.dense_dim + params['prj_dim']*len(params['emb_dims'])
        
        self.prj_dim = params['prj_dim']
        self.emb_dims = params['emb_dims']

        self.crossnet = CrossNet( self.input_dim, params['num_cross_layers'])
        self.dnn = DNNLayer(self.input_dim, params['dnn_dims'])


        self.prj_layer = PrjLayer(self.emb_dims, self.prj_dim)
        self.head_dims = params['head_dims'] + [1]

        head_layers=[]
        head_layers.append(nn.Linear(self.input_dim + params['dnn_dims'][-1], self.head_dims[0]))
        for h in range(1,len(self.head_dims)):
            head_layers.append(nn.ReLU())
            head_layers.append(nn.Linear(self.head_dims[h-1], self.head_dims[h]))
        head_layers.append(nn.Sigmoid())
        self.linear = nn.Sequential(*head_layers)
        

    def forward(self, x):
        dense, embs = x[:, :self.dense_dim], x[:, self.dense_dim:]
        embs = self.prj_layer(embs)
        x = torch.cat([dense, embs.reshape(-1, self.prj_dim*len(self.emb_dims))], dim=-1)
        
        crossnet_out = self.crossnet(x)
        dnn_out = self.dnn(x)
        concat_out = torch.cat([crossnet_out, dnn_out], dim=1)
        y_pred = self.linear(concat_out) 
        
        return y_pred
    


