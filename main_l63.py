#!/usr/bin/python3
"""
Main del entrenamiento base de una red neuronal MLP  para predecir el L63
"""
import sys; sys.path.insert(0, '../')
import numpy as np, os
import matplotlib.pyplot as plt
import torch
from train import train
import dataset as ds
import dyn
import utils
import net

class conf_gral:
    exp_dir   = './dat'  # directorio donde se guardan los datos salidos del experimento
    sexp   = 'l63'          # nombre del experimento
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
class conf_dat:
    seed = 3              #  semilla para los experiemntos
    DynMdl = dyn.L63      #  sistema dinamico
    var_in = [0,1,2]      #  variables de entrada
    var_out= [0,1,2]      #  variables a predecir
    nt_in   = 1           #  cantidad de tiempos de entrada
    nt_out = 1         #  cantidad de tiempos de prediccion
    n_train = 30_000      #  cantidad datos del conj de entrenamiento
    n_val   = 10_000      #  cantidad de validcion y testeo
    batch_size = 16       #  lote de datos a usar en la optimizacion
    normalize = None      #  tipo de normalizacion None, 'gauss', 'minmax'

class conf_train:
    loss    = torch.nn.MSELoss()       # funcion de perdida
    learning_rate = 1.e-3
    n_epochs = 50          
    lvalidation = True         # Validation/early stopping
    freq_epoch = 1             # Frequency of validation
    patience = 20              # Number of epochs before stopping
    lsave   = False             # Save model

nn_types = ['MLP']                      #  tipo de NN: 'MLP','GRU','LSTM'
class conf_net:
    n_hidden = 16
    n_input = len(conf_dat.var_in)
    n_output = len(conf_dat.var_out)

# Global setups
torch.manual_seed(conf_dat.seed)
np.random.seed(conf_dat.seed)
if not os.path.isdir(conf_gral.exp_dir): os.makedirs(conf_gral.exp_dir)    
if not os.path.isdir(conf_gral.exp_dir+'/fig'): os.makedirs(conf_gral.exp_dir+'/fig')    
param_gral=utils.obj2dict(conf_gral)
param_net=utils.obj2dict(conf_net)
param_dat=utils.obj2dict(conf_dat)

# Generate datasets
[loader_train, loader_val, loader_test] = \
    ds.create_dataloaders(**param_dat,**param_gral,
                          dat_type=['train','val','test'])


for nn_type in nn_types:
    # Neural net
    NN = getattr(net, nn_type)
    Net = NN(**param_net).to(conf_gral.device)

    # Training
    best_net,loss_t,loss_v = train( Net,loader_train,loader_val,conf_train,**param_gral )

    x, y = next(iter(loader_test))

    rmse=metrica(x,y,best_net,tlead=np.arange(1,100))

    rmses.append(rmse)
    loss_ts.append(loss_t)
    loss_vs.append(loss_v)
    nets.append(best_net)
    

plt.figure(figsize=(6,4))
for loss_t,loss_v in zip(loss_ts,loss_vs):
    plt.plot(range(len(loss_t)),loss_t,color='C0')
    plt.plot(range(len(loss_v)),loss_v,color='C1')
plt.xlabel('Epoch');
plt.ylabel('Loss');
plt.savefig(conf_gral.exp_dir+f'fig/loss_{conf_gral.sexp}.png')



plt.figure(figsize=(6,4))
plt.plot(range(len(loss_t)),loss_t,color='C0')
plt.plot(range(len(loss_v)),loss_v,color='C1')
plt.xlabel('Epoch');
plt.ylabel('Loss');
plt.savefig(conf_gral.exp_dir+f'fig/loss_{conf_gral.sexp}.png')
