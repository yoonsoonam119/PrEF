import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict
import numpy.random as random
import math
from datetime import datetime
import torch.nn.functional as F
from functools import partial

class Mul(nn.Module):
    def __init__(self, alpha=1.4):
        super(Mul, self).__init__()
        self.alpha = alpha
    def forward(self, x):
        return x*self.alpha

class GLin(nn.Module):
    def __init__(self, dim1, dim2, name, alpha=1, beta=1, fixed_alpha=None, nonlin='ReLU', kaiming_init=False, **kwargs):
        super(GLin, self).__init__()
        self.kwargs = kwargs
        if nonlin == 'ReLU':
            self.nonlin = nn.ReLU()
        elif nonlin == 'Tanh':
            self.nonlin = nn.Tanh()
        elif nonlin == 'Flatten':
            self.nonlin = nn.Flatten()
        elif nonlin == 'Identity':
            self.nonlin = nn.Identity()
        elif nonlin == 'Sigmoid':
            self.nonlin = nn.Sigmoid()
        elif nonlin == 'BigSigmoid':
            self.nonlin = BigSigmoid()
        elif nonlin == 'Softplus':
            self.nonlin = nn.Sequential(Mul(1.404), nn.Softplus(beta=4))
        self.p = nn.Linear(dim1, dim2, **kwargs)
        self.args = [dim1, dim2]
        self.std = alpha/np.sqrt(dim1)
        self.name = name
        if fixed_alpha is not None:
            self.std = fixed_alpha

        if not kaiming_init:
            nn.init.normal_(self.p.weight,std=self.std)
        else:
            nn.init.kaiming_normal_(self.p.weight)

        if self.p.bias is not None:
            nn.init.normal_(self.p.bias,std=self.std*beta)
            #nn.init.normal_(self.p.bias, std=0.2)

    def forward(self, x):
        return self.p(self.nonlin(x))

class BigSigmoid(nn.Module):
    def __init__(self, beta=5):
        super().__init__()
        self.beta = beta
        self.sig = nn.Sigmoid()

    def forward(self, x):
        return self.sig(self.beta*x)

class FCN(nn.Module):
    def __init__(self, start=500, middle=1000, depth=3, num_classes=2, alpha=1, fixed_alpha=None, beta=1, nonlin='ReLU', fixed_y=False, kaiming_init=False, skip=False, frozen=False):
        super(FCN, self).__init__()
        self.skip = skip
        self.fixed_y = fixed_y
        self.frozen = frozen
        self.confidence=1
        self.alpha = alpha
        self.seq = nn.Sequential(
            GLin(start, middle, 'first', alpha=alpha, fixed_alpha=fixed_alpha, beta=beta, nonlin='Flatten', kaiming_init=kaiming_init),
            *[GLin(middle, middle, f'middle{i+1}', alpha=alpha, fixed_alpha=fixed_alpha, beta=beta, nonlin=nonlin, kaiming_init=kaiming_init) for i in range(depth-2)],
            GLin(middle, num_classes, 'last', alpha=alpha, beta=beta, nonlin=nonlin, kaiming_init=kaiming_init)
        )
        self.start = start
        self.middle = middle
        #fuck = torch.cat((torch.diag(torch.ones(self.start))[:self.middle*2//3], torch.randn(self.middle//3, self.start)/np.sqrt(self.start)),dim=0)
        fuck = torch.diag(torch.ones(self.start))[:self.middle]
        self.register_buffer('eg_tensor', fuck)
        self.last = self.seq[-1].p
        self.eg = False

    def change_nonlin(self):
        for seq in self.seq[1:]:
            seq.nonlin = nn.Identity()

    def forward(self, x):
        if self.frozen:
            with torch.no_grad():
                x = self.seq[:-1](x)
            x = self.seq[-1](x)
        elif self.skip:
            init = x
            for i, layer in enumerate(self.seq):
                if layer.args[0] == layer.args[1]:
                    x = layer(x) + init
                else:
                    x = layer(x) + x[:,:layer.args[1]]
        else:
            x = self.confidence * self.seq(x)
        return x

    def until_layer(self, x, layer_idx):
        if self.skip:
            for layer in self.seq[:layer_idx]:
                x = layer(x) + x
        else:
            x = self.seq[:layer_idx](x)
        return self.seq[layer_idx].nonlin(x)

    def except_last(self, x):
        if self.skip:
            for layer in self.seq[:-1]:
                x = layer(x) + x
        else:
            x = self.seq[:-1](x)
        return self.seq[-1].nonlin(x)

    def get_layer(self, idx):
        return self.seq[idx]

    def last(self):
        return self.seq[-1].p

    def get_layer_cnt(self):
        return len(self.seq)

