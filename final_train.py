import mlflow.models.signature
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torchmetrics.classification import BinaryAccuracy
import os
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.nn.functional as F
from final_gdcn import FinalGDCN
from torchmetrics import AUROC
import mlflow

class UMData_train(Dataset):
    def __init__(self, X, y):
        super().__init__()
        self.data = X
        self.labels = y

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
    
class UMData_test(Dataset):
    def __init__(self, pt_path):
        super().__init__()
        data = torch.load(pt_path, weights_only=True).float() 
        self.um = data[:, :2].int()
        self.data = data[:,2:]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.um[idx], self.data[idx]

def train_val_dataset(data_path, frac = 0.1, seed = 42):
    train_data = torch.load(data_path, weights_only=True).float() 
    X, y = train_data[:,:-1], train_data[:, -1]
    X_tr, X_v, y_tr, y_v = train_test_split(X, y, test_size=frac, random_state=seed, stratify=y)
    return UMData_train(X_tr, y_tr), UMData_train(X_v, y_v)

def bal_loss(preds, labels, ce_fcn, foc_g, foc_a, bal_b):
    ce_loss= ce_fcn(preds, labels)
    p=torch.exp(-ce_loss)
    foc_loss = foc_a * (1-p)**foc_g * ce_loss

    w_pos = (1.0 - bal_b) / (1.0 - bal_b**labels.sum())
    w_neg = (1.0 - bal_b) / (1.0 - bal_b**(len(labels)-labels.sum()))
    weights = w_pos / (w_pos+w_neg) * labels + w_neg / (w_pos + w_neg) * (1.0 - labels)

    return (weights * foc_loss).mean()


mlflow.set_experiment('0609_gdcn')
saved_path = ""

# Model Params
dnn_dims = [400, 400] 
dense_dim = 6 + 12 + 6 # u, m, um
# u, ui, um, uc, m, mb, mc, umi
emb_dims = [64, 64, 16, 16, 16, 16, 16, 64]
prj_dim = 16
head_dims=[64, 32]
num_cross_layers = 3

# Training Params
lr, reg, focal_gamma, focal_alpha, bal_beta = 1e-4, 0.01, 0.0, 0.75, 0.95
batch_size, epochs = 1024, 15

gdcn_params = {'init_dim': dense_dim + sum(emb_dims),
                'dnn_dims': dnn_dims,
                'emb_dims': emb_dims,
                'prj_dim': prj_dim,
                'head_dims': head_dims,
                'num_cross_layers': num_cross_layers
                }

train_params = {'lr': lr,
                'reg': reg,
                'focal_gamma': focal_gamma,
                'focal_alpha': focal_alpha,
                'bal_beta': bal_beta,
                'batch_size': batch_size,
                'epochs': epochs
                } 

device = 'mps'
train_data_path = 'final_train_data_256x4.pt'
test_data_path = 'final_test_data_256x4.pt'

if device=='cuda' and torch.cuda.is_available():
    free_gpus = [(i, torch.cuda.memory_allocated(i)) for i in range(torch.cuda.device_count())]
    best_gpu = sorted(free_gpus, key=lambda x: x[1])[0][0]
    device = torch.device(f"cuda:{best_gpu}")
elif device=='mps' and torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device("cpu")

final_model = FinalGDCN(gdcn_params)

if saved_path: 
    final_model.load_state_dict(torch.load(saved_path, weights_only=True, map_location=device))
final_model.to(device)

# TRAIN PART
mlflow.start_run()

train_data, val_data = train_val_dataset(train_data_path)
optimizer = torch.optim.AdamW(final_model.parameters(), lr=lr, weight_decay=reg)
scheduler = ReduceLROnPlateau(optimizer, mode = 'max', patience = 2, factor = 0.3)
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

ce_fcn=nn.BCELoss(reduction='none')
accmetric = BinaryAccuracy().to(device)
auc = AUROC(task='binary')

mlflow.log_params(gdcn_params)
mlflow.log_params(train_params)
mlflow.set_tags({'dataset': train_data_path, 'load_path': saved_path, 'device': device})

run_info = mlflow.active_run().info
print(f"\nSTART FINAL TRAINING - EXP name: {mlflow.get_experiment(run_info.experiment_id).name}, RUN id: {run_info.run_id}\n")
metrics = {'val_auc':0.0, 'val_acc': 0.0, 'max_conf':0.0, 'avg_conf': 0.0, 'lr': 0.0, 'best_auc': 0.0}

for epoch in range(epochs):
    final_model.train()
    

    train_progress=tqdm(enumerate(train_loader),total=len(train_loader),desc=f"Epoch {epoch+1}/{epochs}")
    for i,(inputs,labels) in train_progress:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        preds=final_model(inputs).squeeze()
        loss = bal_loss(preds, labels, ce_fcn, focal_gamma, focal_alpha, bal_beta)

        loss.backward()
        optimizer.step()

        acc = accmetric(preds, labels).item()
        train_progress.set_postfix(loss=loss.item(), acc=acc)
    
    final_model.eval()
    val_preds_all = torch.tensor([])
    val_loss = 0.0
    val_corr = 0.0
    max_conf, avg_conf = 0.0, 0.0
    for val_x, val_y in val_loader:
        val_x, val_y = val_x.to(device), val_y.to(device)
        val_preds = final_model(val_x).squeeze()

        val_preds = val_preds.detach().cpu()
        val_preds_all = torch.cat([val_preds_all, val_preds])
        np_preds = val_preds.numpy()
        max_conf = max(max_conf, np_preds.max())
        avg_conf += np_preds.sum()

        val_corr += accmetric(val_preds, val_y.cpu()).item()*len(val_preds)
    
    # val_loss=val_loss/len(val_data)
    val_auc = auc(val_preds_all, val_data.labels)
    val_acc=val_corr/len(val_data)
    avg_conf /= len(val_data)
    
    scheduler.step(val_auc)
    metrics['val_auc'] = val_auc
    metrics['val_acc'] = val_acc
    metrics['max_conf'] = max_conf
    metrics['avg_conf'] = avg_conf
    metrics['lr'] = scheduler.get_last_lr()[0]

    if val_auc > metrics['best_auc']:

        val_x_np = val_x.cpu().detach().numpy()
        val_signature = mlflow.models.signature.infer_signature(val_x_np, final_model(val_x).cpu().detach().numpy())
        mlflow.pytorch.log_model(final_model, artifact_path='best_model', input_example=val_x_np, signature=val_signature)

        metrics['best_auc'] = val_auc

    mlflow.log_metrics(metrics, step = epoch+1)
    print(f"***** Epoch {epoch+1}, Val AUC: {val_auc}")

    if scheduler.num_bad_epochs > scheduler.patience*2:
        print(f'Early stopping at epoch {epoch}...')
        break

# TEST PART
print("\nGENERATE TEST PREDICTIONS\n")

test_data = UMData_test(test_data_path)
test_df = pd.read_csv("test_format1.csv")

test_res=[]
test_loader = DataLoader(test_data, batch_size = batch_size, shuffle = False)
model_uri = f"runs:/{run_info.run_id}/best_model" 
test_model = mlflow.pytorch.load_model(model_uri)

test_model.to(device)
test_model.eval()

for um, test_x in test_loader:
    test_x = test_x.to(device)
    test_probs = test_model(test_x).detach().cpu()
    test_res.append(torch.cat([um, test_probs], dim=-1))
test_res = torch.cat(test_res, dim = 0).numpy()
test_res = pd.DataFrame(test_res, columns=['user_id','merchant_id','pred'])
test_df = test_df.merge(test_res, on = ['user_id','merchant_id'])
test_df['prob']=test_df['pred']
test_df.drop('pred', axis=1, inplace=True)

test_df.to_csv('prediction.csv',index=False)
mlflow.log_artifact('prediction.csv', 'test_prediction')

mlflow.end_run()
print('END TEST')
