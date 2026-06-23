import torch
import numpy as np

def U1(z: torch.Tensor) -> torch.Tensor:
    return .5 * ( ( torch.norm(z, dim=1) - 2)/ .4 )**2 - torch.log(1e-10 + torch.exp(-.5*((z[:, 0] - 2)/.6)**2 ) + torch.exp(-.5*((z[:, 0]+2)/.6)**2) )

def U2(z: torch.Tensor) -> torch.Tensor:
    return .5 * ( (z[:, 1] - w1(z))/.4 )**2

def U3(z: torch.Tensor) -> torch.Tensor:
    return - torch.log(1e-10 + torch.exp(-.5*( ( z[:,1]-w1(z) ) / .35)**2 ) + torch.exp(-.5*( (z[:, 1] - w1(z) + w2(z))/.35 )**2) )

def U4(z: torch.Tensor) -> torch.Tensor:
    return - torch.log(1e-10 + torch.exp(-.5*( ( z[:,1]-w1(z) ) / .4)**2 ) + torch.exp(-.5*( (z[:, 1] - w1(z) + w3(z))/.35 )**2) )

def w1(z: torch.Tensor) -> torch.Tensor:
    return torch.sin(2*np.pi*z[:, 0]/4)

def w2(z: torch.Tensor) -> torch.Tensor:
    return 3*torch.exp(-.5*( (z[:, 0] - 1)/.6 )**2)

def w3(z: torch.Tensor) -> torch.Tensor:
    x = (z[:, 0] - 1) /.3
    return 3 /(1 + torch.exp(-x))
