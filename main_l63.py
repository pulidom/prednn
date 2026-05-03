#!/usr/bin/python3
"""
Main del entrenamiento base de una red neuronal MLP  para predecir el L63
"""
import sys; sys.path.insert(0, '../')
import numpy as np, os
import matplotlib.pyplot as plt
import torch
from types import SimpleNamespace
from train import train
import dataset as ds
import dyn
import utils
import net

class conf_gral:
    exp_dir   = './dat'  # directorio donde se guardan los datos salidos del experimento
    sexp   = 'l63'          # nombre del experimento
    device = 'cpu'#'cuda' if torch.cuda.is_available() else 'cpu'
    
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
    n_epochs = 150
    lvalidation = True         # Validation/early stopping
    freq_epoch = 1             # Frequency of validation
    patience = 20              # Number of epochs before stopping
    lsave   = False             # Save model

nn_types = ['MLP']                      #  tipo de NN: 'MLP','GRU','LSTM', 'ResBilinearNet'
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

ress = []
for nn_type in nn_types:
    # Neural net
    NN = getattr(net, nn_type)
    Net = NN(**param_net).to(conf_gral.device)

    # Training
    best_net,loss_t,loss_v = train( Net,loader_train,loader_val,conf_train,**param_gral )

    x, y = next(iter(loader_test))

    rmse1,rmse2=utils.metrica(x,y,best_net,max_tlead=100)
    tray,tray_tr = utils.examples(x,y,best_net,[0,1000],max_tlead=100)

    collect = SimpleNamespace(
        net=best_net,
        loss=(loss_t, loss_v),
        rmse=(rmse1, rmse2),
        tray=(tray, tray_tr)
    )
    ress.append(collect)

# Grafico funcion de perdida de entrenamiento y de validacion
plt.figure(figsize=(6,4))
for res in ress:
    plt.semilogy(range(len(res.loss[0])),res.loss[0],color='C0')
    plt.semilogy(range(len(res.loss[1])),res.loss[1],color='C1')
plt.xlabel('Epoch');
plt.ylabel('Loss');
plt.savefig(conf_gral.exp_dir+f'/fig/loss_{conf_gral.sexp}.png')


# Grafico error en funcion del lead time
fig, ax = plt.subplots(2, 1, figsize=(12, 10))
for res in ress:
    ax[0].plot(range(len(res.rmse[0])),res.rmse[0],color='C0')
    ax[1].plot(range(len(res.rmse[0])),res.rmse[1],color='C1')
ax[0].set_xlabel('Lead Time')
ax[0].set_ylabel('RMSE')
ax[1].set_xlabel('Lead Time')
ax[1].set_ylabel('RMSE')
plt.tight_layout()
plt.savefig(conf_gral.exp_dir+f'/fig/rmse_leadtime_{conf_gral.sexp}.png')

# Grafica de dos ejemplos de predicciones
fig, ax = plt.subplots(2, 1, figsize=(12, 10))
for res in ress:
    ax[0].plot(range(res.tray[0].shape[1]),res.tray[0][0,:,0],color='C0')
    ax[0].plot(range(res.tray[0].shape[1]),res.tray[1][0,:,0],color='C1')
    ax[1].plot(range(res.tray[0].shape[1]),res.tray[0][1,:,0],color='C0')
    ax[1].plot(range(res.tray[0].shape[1]),res.tray[1][1,:,0],color='C1')
ax[0].set_xlabel('Time')
ax[0].set_ylabel('x')
ax[1].set_xlabel('Time')
ax[1].set_ylabel('x')
plt.tight_layout()
plt.savefig(conf_gral.exp_dir+f'/fig/preds_{conf_gral.sexp}.png')
