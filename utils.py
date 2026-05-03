import numpy as np
import torch.nn as nn
import torch

def to_tensor(x, device='cpu'): return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
torch.Tensor.tonp = lambda self: self.detach().cpu().squeeze().numpy()

def obj2dict(obj):
    " Changes from object variables to dictionary"
    a=dict((key, value) for key, value in obj.__dict__.items() 
         if not callable(value) and not key.startswith('__'))
    return a
                
class dict2obj:
    " Dictionary 2 objetc use: a=dict2obj(**dictio) "
    def __init__(self, **entries):
        self.__dict__.update(entries)

def metrica(x0, xtrue, Mdl, max_tlead=20):
    """ Hago forecasts en toda la serie de tiempo con lead times hasta max_tlead
        x0 y xtrue estan desfasados en un tiempo  x0 k-1 xtrue k
    """
    nt = x0.shape[0]
    
    n_samples = nt - max_tlead + 1
    
    x = x0[:n_samples].clone()
    mse = np.zeros(max_tlead)
    rmse = np.zeros(max_tlead)
    
    Mdl.eval()
    with torch.no_grad():
        for i_tlead in range(1, max_tlead + 1):
            x = Mdl(x)
            
            target = xtrue[i_tlead-1 : n_samples + i_tlead - 1]

            sq_err = (x - target)**2
            mse_step = torch.mean(sq_err).item()
            rmse_per_sample = torch.sqrt(sq_err.mean(1))

            # promedio espacio-tiempo (mas sensible a extremos)
            mse[i_tlead-1] = mse_step
            rmse[i_tlead-1] = torch.mean(rmse_per_sample).item()
    return np.sqrt(mse),rmse

def examples(x0, xtrue, Mdl, t0=[0,1000], max_tlead=20):
    """ Hago forecasts de ejemplo
    """
    nt = x0.shape[0]
    
    x = xtrue[t0].clone()
    x_t =np.zeros((max_tlead+1, len(t0), x0.shape[2]))
    xtrue_t = np.zeros((max_tlead+1, len(t0), x0.shape[2]))
    for  it,idx in enumerate(t0):
        xtrue_t[:,it,:] = xtrue[idx : idx + max_tlead+1].squeeze().cpu().numpy()

    x_t[0] = x.squeeze().cpu().numpy()
    Mdl.eval()
    with torch.no_grad():
        for i_tlead in range(1, max_tlead + 1):
            x = Mdl(x)
            x_t[i_tlead] = x.squeeze().cpu().numpy()
            
    return x_t.swapaxes(0,1),xtrue_t.swapaxes(0,1)

#def metrica(x0,xtrue,Mdl,tlead=[5,10,20]):
#    """ Hago forecasts en toda la serie de tiempo con lead times tlead 
#        x0 y xtrue estan desfasados en un tiempo  x0 k-1 xtrue k
#    """
#    print(x0.shape)
#    nt=x0.shape[0]
#    rmse=[]
#    for nstep in tlead:
#        nint=nt//nstep-1 # numero de intervalos de forecasts
#        mse1=0; it0=0
#        for iint in range(nint):
#            x=x0[it0]
#            for it in range(nstep):
#                x = Mdl(x)
#            error=(xtrue[it0+nstep-1,:]-x).cpu().detach().numpy() ### puedo predecir la verdad y listo
#            print(error.shape)
#            quit()
#            mse1+=np.mean(error**2) ### falta distinguir entre estado y tiempo
#            it0+=nstep
#
#        rmse.append(np.sqrt(mse1)/nint)   
#    return np.array(rmse)

def metrica_rnn(x0,xtrue,Mdl,tlead=[5,10,20]):
    """ Hago forecasts en toda la serie de tiempo con lead times tlead 
        x0 tiene kpast times y xtrue estan desfasados en un tiempo  x0 k-1 xtrue k
    """
    nt=x0.shape[0]
    rmse=[]
    for nstep in tlead:
        nint=nt//nstep-1 # numero de intervalos de forecasts
        mse1=0; it0=0
        for iint in range(nint):
            x00=x0[it0][None,...]
            for it in range(nstep):
                x = Mdl(x00)
                #print('antes',x00)#[...,0])
                #print(x)
                x00 = torch.cat((x00,x[:,None,:]),1)[:,1:,:]
                #print('despues',x00)#[...,0])
                #quit()
            error=(xtrue[it0+nstep-1,:]-x).cpu().detach().numpy()
            mse1+=np.mean(error**2)
            it0+=nstep

        rmse.append(np.sqrt(mse1)/nint)   
    return np.array(rmse)
