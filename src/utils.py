import os
import numpy as np
import torch

def mkdir(path):
    try:
        os.mkdir(path)
    except FileExistsError:
        pass

def dump(yamlfile, path):
    dir_name = yamlfile[:-5]
    out_path = os.path.join(path, dir_name)
    mkdir(out_path)

def y_transform(y, outs):
    if len(outs.shape) == 1:
        num_classes = 1
    else:
        num_classes = outs.shape[1]
    if num_classes > 1 and len(y.shape) == 1:
        y = torch.nn.functional.one_hot(y, num_classes= num_classes).detach().numpy()
    else:
        y = y.detach().numpy()
    return y, float(num_classes)

def repeats(repeat):
    if repeat == 1:
        return 1
    else:
        return repeat - 1

def smart_dim(a):
    if len(a.shape) == 1:
        return np.expand_dims(a,1)
    return a
