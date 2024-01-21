import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
#from measures import nc1_method2

class Info():
    def __init__(self, module_names, num_classes):
        self.modules = module_names
        self.cnt = 0
        self.acc = 0
        self.loss = 0
        self.train_cnt = 0
        self.train_acc = 0
        self.train_loss = 0
        self.norm = 0
        self.num_classes = num_classes
        self.ckas = {}

    def add(self, out, y, train=False):
        if train:
            self.train_acc += self._acc(out,y)
            self.train_loss += self._loss(out,y)
            self.train_cnt += len(y)

        else:
            self.acc += self._acc(out,y)
            self.loss += self._loss(out,y)
            self.cnt += len(y)

    def _loss(self, x, y):
        return np.sum(np.power(x-y,2))

    def _acc(self,x,y):
        return np.sum(np.argmax(x,axis=1) == np.argmax(y,axis=1)).astype('float')

    def get_cka(self, name, features, dnn_outs):
        self.ckas[name] = float(get_cka(features, dnn_outs))

    #def get_nc(self):
    #    self.nc1 = nc1_method2(self.feature_module.phi, self.feature_module.y)
    #    print('nc1', self.feature_module.module_name, self.nc1)

    def pp(self, *xs):
        return ['%s' % float('%.2g' % x) for x in xs]

    def get(self):
        print(*self.pp(self.acc/self.cnt, self.loss/self.cnt))
        d = {
             'acc': float(self.acc/self.cnt),
             'loss': float(self.loss/self.cnt),
             'norm': float(self.norm),
             'cka': self.ckas,
             'num_classes': self.num_classes
            }
        if self.train_cnt > 0:
            d['train_acc'] = float(self.train_acc/self.train_cnt)
            d['train_loss'] = float(self.train_loss / self.train_cnt)
        return d

def mkdir(args):
    yaml_name = os.path.split(args.yamlpath)[-1][:-5]
    path = os.path.join(args.output, 'data/', yaml_name)
    try:
        os.mkdir(path)
    except FileExistsError:
        pass
    return yaml_name, path

def dump(yamlfile, path):
    dir_name = yamlfile[:-5]
    out_path = os.path.join(path, dir_name)
    mkdir(out_path)

def clear_files(dump_path, filenames):
    for filename in filenames:
        target_file = os.path.join(dump_path, f'{filename}.npy')
        if os.path.exists(target_file):
            os.remove(target_file)

def load_from_npy(path2file, filename):
    mat = []
    file = os.path.join(path2file, filename)
    with open(file, 'rb') as f:
        while True:
            try:
                mat.append(np.load(f, allow_pickle=False))
            except ValueError:
                break

    return np.concatenate(mat, axis=0).astype('float32')


#def y_transform(y, outs):
#    if len(outs.shape) == 1:
#        num_classes = 1
#    else:
#        num_classes = outs.shape[1]
#    if num_classes > 1 and len(y.shape) == 1:
#        y = torch.nn.functional.one_hot(y, num_classes= num_classes).detach().numpy()
#    else:
#        y = y.detach().numpy()
#    return y, float(num_classes)

def init_batch_norm(model, train_loader, cnt=10):
    model.train()
    device = next(model.parameters()).device
    for _ in range(cnt):
        for x, y in train_loader:
            model(x.to(device))
    print('batchnorm initialized')
    model.zero_grad()
    model.eval()
    return

def normalize(mat):
    norms = np.linalg.norm(mat, axis=0)
    mat /= np.expand_dims(norms, 0)
    return np.mean(np.power(norms,2))

def get_y_form(model, loader):
    device = next(model.parameters()).device
    for x, y in loader:
        outs = model(x.to(device))
        if len(outs.shape) == 1:
            num_classes = 1
        else:
            num_classes = outs.shape[-1]
        if tuple(y.size()) == tuple(outs.shape):
            y_type = 'base'
        elif isinstance(y, (torch.LongTensor, torch.cuda.LongTensor)):
            y_type = 'one_hot'
        break
    return y_type, num_classes

def y_transform(y, y_type, num_classes):
    if y_type == 'base':
        y = y.detach().numpy()
    elif y_type == 'one_hot':
        y = F.one_hot(y, num_classes = num_classes).detach().numpy()
    return y

def repeats(repeat):
    if repeat == 1:
        return 1
    else:
        return repeat - 1

def smart_dim(a):
    if len(a.shape) == 1:
        return np.expand_dims(a,1)
    return a

def center(mat):
    print(mat.shape)
    mat -= np.ones([1,mat.shape[0]])@mat/(mat.shape[0])

def cka_from_raw(mat1,mat2):
    #mat must be nXp or nXc
    center(mat1)
    center(mat2)
    top = np.sum(np.power(mat1.T@mat2,2))
    bot = np.linalg.norm(mat1.T@mat1) * np.linalg.norm(mat2.T@mat2)
    return top/bot

def get_cka(feature_matrix, dnn_out_matrix):
    if isinstance(feature_matrix, list):
        feature_matrix = np.concatenate(feature_matrix, axis=0).astype('float32')
    if isinstance(dnn_out_matrix, list):
        dnn_out_matrix = np.concatenate(dnn_out_matrix, axis=0).astype('float32')
    u, s, v = np.linalg.svd(dnn_out_matrix, full_matrices=False)
    return cka_from_raw(feature_matrix, u)
