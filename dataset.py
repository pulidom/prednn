""" Generate/Load data from a dynamical system and
         put into a data loader suitable for pytorch 
"""
import os,sys;  sys.path.insert(0, '../')
import numpy as np
import numpy.random as rnd
from numpy.lib.stride_tricks import sliding_window_view
import my_pyplot as plt
import torch
from torch import nn
from torch.utils.data import Dataset
from torch.utils import data 
from dyn import L63

def create_dataloaders(
        seed=3,              #  semilla para los experiemntos
        DynMdl=L63,          #  sistema dinamico
        var_in =[0,1,2],     #  variables de entrada
        var_out=[0,1,2],     #  variables a predecir
        nt_in  = 1,         #  cantidad de tiempos de entrada
        nt_out = 1,        #  cantidad de tiempos de prediccion
        n_train = 30_000,    #  cantidad datos del conj de entrenamiento
        n_val   = 10_000,    #  cantidad de validcion y testeo
        batch_size = 16,     #  lote de datos a usar en la optimizacion
        normalize = None,    #  tipo de normalizacion None, gauss, minmax
        device = 'cpu',      #  donde corre cpu o cuda
        sexp   = 'l63',      #  tipo de experimento
        exp_dir =  './tmp',  #  directorio del experimento donde guarda
        dat_type=['train','val']
        ):
    """
    Lee o genera los datos de un sistema dinamico y luego carga los data loaders
    """

    Mdl = DynMdl()
    
    dat_spec = {'train' : (n_train, batch_size, True),
                'val' : ( n_val, n_val, False),
                'test' : (n_val, n_val, False),}
    
    loaders = []
    for dat_name in dat_type:
        
        nt, batch_size, shuffle = dat_spec[dat_name]
            
        print(exp_dir + '/' +  dat_name, nt)
        dat = Mdl.read_ts(exp_dir + '/' + dat_name + '.npz', nt=nt)

        dset = DriveData(dat, nt_in=nt_in, nt_out=nt_out, 
                            jvar_in=var_in, jvar_out=var_out,
                         device = device,
                         normalize=normalize)

        if False:
            figfile=exp_dir+f'./fig/l63_dset.png'
            fig, ax = plt.subplots(3,1,figsize=(7,7))
            ax[0].plot(dset.xs[50,:,0])
            ax[0].plot(dset.xs[50,:,1])
            ax[1].plot(dset.xs[100,:,0])
            ax[1].plot(dset.xs[100,:,1])
            ax[2].plot(dset.xs[150,:,0])
            ax[2].plot(dset.xs[150,:,1])
            plt.tight_layout()
            fig.savefig(figfile)
            plt.close()
        
        loader = data.DataLoader(dset, batch_size=batch_size, shuffle=shuffle)
        loaders.append(loader)
    
    return loaders #loaders[0], loaders[1]

class DriveData(Dataset):
    """ Dada la serie de tiempos la deja lista para utilizar con el DataLoader de pytorch 
    nt_in=1,nt_out=1,  number of time of input and of output variables
     los chunks se eligen cada nt_in tiempos
    """
    def __init__(self,dat, # time series
                 device='cpu',
                 nt_in=1,nt_out=1, # number of time of input and of output
                 nt_jump=None, # jump between windows/intervals
                 jvar_in=[0,2],jvar_out=[0], # input (covariates) and output variables
                 normalize=None,
                 ldeepar=True,
                 ):
        
        if nt_jump is None: nt_jump = nt_in # solapamiento de la serie de tiempo
            
        self.xs,self.ys = self.chunks(dat,nt_in,nt_out,nt_jump,
                                      jvar_in,jvar_out,
                                      ldeepar=ldeepar)

        self.x_data = torch.from_numpy(np.asarray(self.xs,dtype=np.float32)).to(device)
        self.y_data = torch.from_numpy(np.asarray(self.ys,dtype=np.float32)).to(device)

        if normalize is not None:
            Norm_x=Normalizator(self.x_data,tipo=normalize)
            Norm_y=Normalizator(self.y_data,tipo=normalize)
            self.x_data = Norm_x.normalize(self.x_data)
            self.y_data = Norm_y.normalize(self.y_data)

        self.lenx=self.xs.shape[0]
        
    def __getitem__(self,index):
        return self.x_data[index], self.y_data[index]    
    def __len__(self):
        return self.lenx
    def getnp(self):
        """ Get numpy data """
        return self.xs, self.ys
        
    def chunkea(var,n=15):
        """ redimensiona la serie de tiempo sin repeticion  """
    
        nchunks=var.shape[0]//n
        return var[:nchunks*n].reshape((nchunks,n,var.shape[-2],var.shape[-1]))
    
    def chunks(self,dat,nt_in,nt_out,nt_jump,jvar_in,jvar_out,ldeepar=True):
        """ Divide data in chunks for recursive NNs 
            Los covariates se asumen conocidos para el forecast
             No repite la entrada.
        """

        dat=sliding_window_view(dat,(nt_in+nt_out,dat.shape[1]))[::nt_jump, 0,...]
        #saltos de nt_in para no repetir la entrada

        if ldeepar:
            x=dat[:,:-1,jvar_in]
            y=dat[:,1:,jvar_out]
        else:
            x=dat[:,:nt_in,jvar_in]
            y=dat[:,nt_in:,jvar_out]
#        covariates=dat[:,:,jcovariates]
       
        return x,y#,covariates
    

class Normalizator(nn.Module):
    def __init__(self, X, tipo='gauss'):
        super().__init__()
        self.tipo = tipo
        
        # Registrar buffers # si los quiero guardar en la red
        #self.register_buffer('mean', None)
        #self.register_buffer('std', None)
        #self.register_buffer('min_val', None)
        #self.register_buffer('max_val', None)
        
        if self.tipo == 'gauss':
            self.normalize = self.normalize_gauss
            self.desnormalize = self.desnormalize_gauss
            self.media = torch.mean(X, dim=(0, 1))
            self.std = torch.std(X, dim=(0, 1))
        elif self.tipo == 'minmax':
            self.normalize = self.normalize_minmax
            self.desnormalize = self.desnormalize_minmax
            self.min_val = torch.min(X, dim=(0, 1))[0]
            self.max_val = torch.max(X, dim=(0, 1))[0]
    
    def normalize_gauss(self, X):
        return (X - self.media) / self.std
    
    def desnormalize_gauss(self, Xnorm):
        return self.media + self.std * Xnorm
        
    def normalize_minmax(self, X):
        return (X - self.min_val) / (self.max_val - self.min_val)
    
    def desnormalize_minmax(self, Xnorm):
        return self.min_val + (self.max_val - self.min_val) * Xnorm  # ← Xnorm corregido

    
#-------------------------------------------------------------------    
    
if __name__=="__main__":

    nt=20_000
    dat_fl=f'./tmp/ts-{nt}.npz'
   # dat_fl=f'./dat/l63/ts-{nt}.npz'
    
    Mdl= L63()
    dat = Mdl.read_ts(dat_fl,nt=nt)
    Dataset=DriveData(dat,
                      nt_in=5,
                      nt_out=10,
                      jvar_in=[0,2],jvar_out=[0], # input and output variables
                      )

    
    figfile=f'./tmp/l63_ts.png'

    fig, ax = plt.subplots(3,1,figsize=(7,7))
    ax[0].plot(dat[1000:2000,0])
    ax[1].plot(dat[5_000:7_000,0])
    ax[2].plot(dat[10_000:12_000,0])
    plt.tight_layout()
    fig.savefig(figfile)
    plt.close()
