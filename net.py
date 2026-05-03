import torch
import torch.nn as nn

class MLP(torch.nn.Module):
    def __init__(self, n_input=1, n_hidden=16, n_output=1, act_fn=nn.ReLU):
        super().__init__()
        # Definimos la arquitectura base (tu Sequential original)
        self.model = torch.nn.Sequential(
            nn.Linear(n_input, n_hidden),
            act_fn(),
            nn.Linear(n_hidden, n_hidden),
            act_fn(),
            nn.Linear(n_hidden, n_output)
        )

    def forward(self, x):
        # El forward estándar para entrenamiento a un paso: x_t -> x_{t+1}
        return self.model(x)
    
class Bilinn(nn.Module):
    " Combine a bilinear with a linear transformation "
    def __init__(self,n_input=1, n_hidden=16, n_output=1, act_fn=nn.ReLU):
        super().__init__()
        self.lm1 = nn.Bilinear(n_input,n_input,n_output,bias=False)
        self.lm2 = nn.Linear(n_input,n_output,bias=False)
        # initialization of the weigths
        nn.init.xavier_uniform_(self.lm1.weight)
        nn.init.xavier_uniform_(self.lm2.weight)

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
