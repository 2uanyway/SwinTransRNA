import os
import argparse
import pandas as pd
import numpy as np
import  torch
from    torch import nn
from    torch.nn import functional as F
from    torch import optim
import  torch.utils.data as Data
from    sklearn.model_selection import KFold
import  pickle as pkl
from model import Transformer
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.utils.class_weight import compute_class_weight




parser = argparse.ArgumentParser(description="""Main script of PhaSUIT.""")
parser.add_argument('--trainfile', help='patches for training',  default = 'converted_train')
parser.add_argument('--valfile', help='patches for validation',  default = 'converted_val')
parser.add_argument('--trainlabel', help='patches for training',  default = 'converted_train_label')
parser.add_argument('--vallabel', help='patches for validation',  default = 'converted_val_label')
parser.add_argument('--nepoch', help='number of epoch for training', type=int)
parser.add_argument('--midfolder', help='pth to midfolder foder', default = 'data/csv_data/')
parser.add_argument('--out', help='pth to the output foder', default = 'results/models/out/')
parser.add_argument('--task', help='trianing model on binary task or multi-class task', default = 'binary')
parser.add_argument('--dropout', type=float, default=0.32)
parser.add_argument('--weight_decay', type=float, default=0.0001)
parser.add_argument('--label_smoothing', type=float, default=0.0)
parser.add_argument('--mixup_alpha', type=float, default=0.0)
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--clip_grad_norm', type=float, default=0.0)
parser.add_argument('--embed_size', type=int, default=128)
parser.add_argument('--patience', type=int, default=0)
inputs = parser.parse_args()


mid_fn = inputs.midfolder
out_fn = inputs.out
task   = inputs.task
nepoch = inputs.nepoch
converted_train = inputs.trainfile
converted_val   = inputs.valfile
converted_train_label = inputs.trainlabel
converted_val_label   = inputs.vallabel
dropout = inputs.dropout
weight_decay = inputs.weight_decay
label_smoothing = inputs.label_smoothing
mixup_alpha = inputs.mixup_alpha
batch_size = inputs.batch_size
clip_grad_norm = inputs.clip_grad_norm
embed_size = inputs.embed_size
patience = inputs.patience



os.makedirs(out_fn, exist_ok=True)
converted_train = pkl.load(open(f"{mid_fn}/{converted_train}", 'rb'))
converted_test  = pkl.load(open(f"{mid_fn}/{converted_val}", 'rb'))

train_labels = pkl.load(open(f"{mid_fn}/{converted_train_label}", 'rb'))
test_labels  = pkl.load(open(f"{mid_fn}/{converted_val_label}", 'rb'))



# Labels are already in numeric format (0, 1), no need for string mapping
train_labels = np.array(train_labels)
test_labels = np.array(test_labels)
num_of_class = len(set(train_labels))

if task == 'binary':
    label2int = {0: 'non-PVP', 1: 'PVP'}
    df = pd.DataFrame({'intlabel': [0, 1], 'strlabel': ['non-PVP', 'PVP']})
    df.to_csv(f'{out_fn}/label2int_binary.csv', index=False)
else:
    unique_labels = sorted(set(train_labels))
    label2int = {idx: f'class_{idx}' for idx in unique_labels}
    df = pd.DataFrame({'intlabel': list(label2int.keys()), 'strlabel': list(label2int.values())})
    df.to_csv(f'{out_fn}/label2int_multi.csv', index=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def reset_model():
    model = Transformer(
                src_vocab_size = converted_train.shape[2],
                src_pad_idx = 0,
                device=device,
                max_length=converted_train.shape[1],
                dropout=dropout,
                out_dim=num_of_class,
                embed_size=embed_size
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0002, weight_decay=weight_decay)
    loss_func = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    return model, optimizer, loss_func




def return_batch(train_sentence, label, flag, drop, bs):
    X_train = torch.from_numpy(train_sentence).float()
    y_train = torch.from_numpy(label).long()
    train_dataset = Data.TensorDataset(X_train, y_train)
    training_loader = Data.DataLoader(
        dataset=train_dataset,    
        batch_size=bs,
        shuffle=flag,               
        num_workers=0,
        drop_last=drop              
    )
    return training_loader

def return_tensor(var, device):
    return torch.from_numpy(var).to(device)


model, optimizer, loss_func = reset_model()

if torch.cuda.device_count() > 1:
    print(f'Use {torch.cuda.device_count()} GPUs!\n')
    model = nn.DataParallel(model)

model.to(device)





training_loader = return_batch(converted_train, train_labels, flag = True, drop=False, bs=batch_size)
test_loader = return_batch(converted_test, test_labels, flag = False, drop=False, bs=batch_size)
max_f1 = 0
no_improve = 0
for epoch in range(nepoch):
    _ = model.train()
    for step, (batch_x, batch_y) in enumerate(training_loader): 
        x = batch_x.to(device)
        y = batch_y.to(device)
        if mixup_alpha > 0:
            lam = np.random.beta(mixup_alpha, mixup_alpha)
            index = torch.randperm(x.size(0)).to(device)
            mixed_x = lam * x + (1 - lam) * x[index]
            prediction = model(mixed_x)
            loss = lam * loss_func(prediction.squeeze(1), y) + (1 - lam) * loss_func(prediction.squeeze(1), y[index])
        else:
            prediction = model(x)
            loss = loss_func(prediction.squeeze(1), y)
        optimizer.zero_grad()
        loss.backward() 
        if clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
        optimizer.step()
    _ = model.eval()
    with torch.no_grad():
        all_pred = []
        for step, (batch_x, batch_y) in enumerate(test_loader): 
            logit = model(batch_x.to(device))
            pred  = np.argmax(logit.squeeze(1).cpu().detach().numpy(), axis=1).tolist()
            all_pred += pred
        f1 = f1_score(test_labels, all_pred, average='weighted')
        if max_f1 < f1:
            max_f1 = f1 
            no_improve = 0
            if task == 'binary':
                torch.save(model.state_dict(), f'{out_fn}/transformer_binary.pth')
            else:
                torch.save(model.state_dict(), f'{out_fn}/transformer_multi.pth')
            print("testing:")
            print(classification_report(test_labels, all_pred))
            all_pred = []
            all_label = []
            for step, (batch_x, batch_y) in enumerate(training_loader):
                logit = model(batch_x.to(device))
                pred  = np.argmax(logit.squeeze(1).cpu().detach().numpy(), axis=1).tolist()
                all_pred += pred
                all_label += batch_y.cpu().detach().numpy().tolist()
            all_label = np.array(all_label).reshape(-1)
            print("training:")
            print(classification_report(all_label, all_pred))
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break
           