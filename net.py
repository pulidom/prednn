import torch
import torch.nn as nn

class MLP(torch.nn.Module):
    def __init__(self, n_input=1, n_hidden=16, n_output=1, act_fn=nn.ReLU):
        super().__init__()
        # Definimos la arquitectura base 
        self.fc = torch.nn.Sequential(
            nn.Linear(n_input, n_hidden),
            act_fn(),
            nn.Linear(n_hidden, n_hidden),
            act_fn(),
            nn.Linear(n_hidden, n_output)
        )

    def forward(self, x):
        return self.fc(x)
    
class Bilinn(nn.Module):
    " Combine a bilinear with a linear transformation "
    def __init__(self,n_input=1, n_hidden=16, n_output=1, act_fn=nn.ReLU): # mantengo same input?
        super().__init__()
        self.lm1 = nn.Bilinear(n_input,n_input,n_output,bias=False)
        self.lm2 = nn.Linear(n_input,n_output,bias=False)

        self.init_weights()

    def init_weights(self):
        # 1. Initialize Linear part with Xavier
        nn.init.xavier_uniform_(self.lm2.weight)
        
        # 2. Initialize Bilinear part to be very small
        nn.init.kaiming_uniform_(self.lm1.weight, a=np.sqrt(5))
        with torch.no_grad():
            self.lm1.weight.mul_(0.1) # Dampen the quadratic terms initially
    def forward(self, X):
        out = self.lm1(X,X) + self.lm2(X)
        return out
    

class Regressive(nn.Module):
    def __init__(self, model_base):
        super(Regressive, self).__init__()
        self.model_base = model_base

    def forward(self, x):
        return self.model_base(x)

    def predict(self, x0, nt):
        """
        Prediccion recurrente para nt pasos.
        """
        x_long = torch.zeros((nt, x0.shape[-1]))
        
        current_x = x0.detach().clone()
        if current_x.dim() == 1:
            current_x = current_x.unsqueeze(0)
            
        x_long[0, :] = current_x
        
        with torch.no_grad():
            for it in range(1, nt):
                current_x = self.model_base(current_x)
                x_long[it, :] = current_x
                
        return x_long

    import torch

class GRUNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_layers, 
                 drop_prob=0.2, sw_twolayer=False, sw_bilin=False):
        super(GRUNet, self).__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.sw_twolayer = sw_twolayer
        
        # The GRU layer: batch_first=True means input shape is (Batch, Seq, Feature)
        self.gru = nn.GRU(input_dim, hidden_dim, n_layers, 
                          batch_first=True, dropout=drop_prob if n_layers > 1 else 0)
        
        if sw_bilin:
            self.outhead = Bilinn(hidden_dim, output_dim)
        elif sw_twolayer:
            self.outhead = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, output_dim)
            )
        else:
            self.outhead = nn.Linear(hidden_dim, output_dim)
        

    def forward(self, x, h=None):
        """
        x: (batch_size, seq_len, input_dim)
        h: (n_layers, batch_size, hidden_dim) - optional
        """
        out, h_next = self.gru(x, h)
        
        last_step = out[:, -1, :]
        
        prediction = self.outhead(last_step)
        
        return prediction, h_next

class ResBilinearNet(nn.Module):
    """ Esto seria en esencia un esquema de Euler
         con la estructura cuadratica de Lorenz
    """ 
    def __init__(self, n_input=1, n_hidden=None, n_output=1, act_fn=None):
        super(ResBilinearNet, self).__init__()
        self.blm = bilinn(input_dim, output_dim)
        self.to(device)

    def forward(self, x):
        # s_{t+1} = s_t + f_theta(s_t)
        return x + self.blm(x)
