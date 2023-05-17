import matplotlib
matplotlib.use('Agg')
import numpy as np
import numpy.random as random
from numpy.polynomial.polynomial import Polynomial as P
from numpy.polynomial.legendre import Legendre as L
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from hessian import Fast_Hessian, Kernel_Machine_Last
from torch.distributions.exponential import Exponential
from torch.distributions.normal import Normal
from data_processor import get_loader, Loader_Dispensor, change_loader2
from train_package.train2 import train_loop, init_batch_norm
from train_package.model import fc, hc, pc, sc, cnn, mc
import argparse
import os
import copy
from save_load import YamlReader
from hessian import Save_Hessian,get_params
from executor import Dispensor, RangeSampler, ChopSampler, ListSampler
from functools import partial
from collections import OrderedDict
import yaml

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
name2symbol = {'init': r'$\mathcal{H}_{\theta(t_0)}$',
               'trained': r'$\mathcal{H}_{\theta(T)}$',
               'trained2': r'$2NTK_{\theta(T)}$',
               'init_ntk': r'$\hat f_{NTK_{\theta(t_0)}}$',
               'trained_ntk': r'$\hat f_{NTK_{\theta(T)}}$',
               'trained2_ntk': r'$2\hat f_{NTK_{\theta(T)}}$',
               'init_dnn': r'$\hat f_{DNN_{\theta(t_0)}}$',
               'trained_dnn': r'$\hat f_{DNN_{\theta(T)}}$',
               'trained_ratio': r'$ || \hat w_{DNN} / \hat w_{NTK} ||^2_2$',
               }

class Info():
    def __init__(self, filename):
        self.filename = filename
        self.cnt = 0
        self.acc = 0
        self.loss = 0
        self.norm = 0

    def add(self, out, y):
        self.acc += self._acc(out,y)
        self.loss += self._loss(out,y)
        self.cnt += len(y)

    def _loss(self, x, y):
        if x.shape == y.shape:
            return np.sum(np.power(x-y,2))
        else:
            y_expand = np.zeros(list(x.shape))
            for i,k in enumerate(y):
                y_expand[i,k] = 1
            return np.sum(np.power(x-y_expand,2))

    def _acc(self,x,y):
        if x.shape == y.shape and len(x.shape)==1:
            return np.sum(x*y > 0).astype('float')
        else:
            return np.sum(np.argmax(x,axis=1) == np.argmax(y,axis=1)).astype('float')


    def pp(self, *xs):
        return ['%s' % float('%.2g' % x) for x in xs]

    def get(self):
        print(' '.join([f'{self.filename}'] + self.pp(self.acc/self.cnt, self.loss/self.cnt)))
        d = {'name': self.filename,
             'acc': float(self.acc/self.cnt),
             'loss': float(self.loss/self.cnt),
             'norm': float(self.norm)}
        return d

def dump(eig, true_projection, self_projections, name, fix_path=None, ts=''):
    if fix_path is not None:
        dump_path = fix_path
    else:
        dump_path = f'{args.output}/data/{args.exp_name}/'
    np.save(f'{dump_path}/{name}_eig{ts}', eig)
    np.save(f'{dump_path}/{name}_tp{ts}', true_projection)

    for suffix, sp in self_projections.items():
        np.save(f'{dump_path}/{name}_{suffix}{ts}', sp)

def dump_infos(args, *infos, fix_path=None):
    if fix_path is not None:
        dump_path = fix_path
    else:
        dump_path = f'{args.output}/data/{args.exp_name}/'
    for info in infos:
        with open(f"{dump_path}/{info.filename}.yaml", 'w') as f:
            yaml.dump(info.get(), f, default_flow_style=False)

def get_kernel(model, data, layer_idx):
    model.eval()
    km = Kernel_Machine_Last(model, data, layer_idx=layer_idx)
    return km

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

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--worker_cnt", help="total workers", type=int, default=1)
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.getcwd())
    parser.add_argument("-p", "--localpath", help="localoutputpath", type=str, default=None)
    parser.add_argument("-m", "--modelfile", help="model_file", type=str, default='base.data')
    parser.add_argument("-d", "--data_cnt", help="data_cnt", type=int, default=1000)
    parser.add_argument("-i", "--init_diff", help="diff_to_init", type=bool, default=False)
    parser.add_argument("-b", "--diff_basis", help="diff_basis", type=bool, default=False)
    parser.add_argument("-r", "--repeats", help="repeats", type=int, default=10)
    parser.add_argument("-e", "--exp_name", help="exp_name", type=str, default='')
    parser.add_argument("-t", "--name_file_mode", help="name_file_mode", type=int, default=3)
    args = parser.parse_args()
    yamlreader = YamlReader(args.output)

    model = yamlreader.get_model()
    name_file_modes = [
        [('init', '/data/init.data')],
        [('trained', '/data/trained.data')],
        [('trained', '/data/trained.data'), ('init', '/data/init.data')],
        [('trained', '/data/trained.data'), ('init', '/data/init.data'), ('5', '/data/epoch_5.data'), ],
        [('init', '/data/init.data'), ('5', '/data/epoch_5.data'), ('trained', '/data/trained.data')],
        [('mnist_pretrain', 'pretrained_narrow_resnet_mnist.data'), ('mnist_posttrain', 'trained_narrow_resnet_mnist.data'), ],
        [('690', '/data/epoch_650.data'), ('740', '/data/epoch_740.data'),('990', '/data/epoch_990.data')],
        [('30', '/data/epoch_30.data')]
    ]
    #name_files = [('init','/data/init.data'), ('1e-01', '/data/1e-01.data'), ('1e-02', '/data/1e-02.data'),
    #              ('1e-03', '/data/1e-03.data'), ('1e-04', '/data/1e-04.data'), ('1e-05', '/data/1e-05.data'),
    #              ('1e-06', '/data/1e-06.data'), ('1e-07', '/data/1e-07.data')]
    #name_files = [('init','/data/init.data'), ('5', '/data/epoch_5.data'), ('10', '/data/epoch_10.data'),
    #              ('30', '/data/epoch_30.data'), ('100', '/data/epoch_100.data'),  ('trained', '/data/trained.data')]
    #name_files = [('init','/data/init.data'), ('5', '/data/epoch_9.data'), ('trained', '/data/trained.data')]
    #name_files = [('init','/data/init.data'), ('5', '/data/epoch_500.data'), ('10', '/data/epoch_690.data'),
    #              ('30', '/data/epoch_700.data'), ('100', '/data/epoch_100.data'),  ('trained', '/data/trained.data')]
    #name_files = [('5', '/data/epoch_5.data'), ('10', '/data/epoch_10.data')]
    #name_files = [('trained', '/data/epoch_200.data')]
    #name_files = [('init','/data/init.data')]
    #name_files = [('trained', '/data/trained.data')]
    #name_files = [('trained', '/data/aligned.data')]
    #name_files = [('aligned', '/data/aligned_backup.data'),('trained', '/data/trained.data')]
    #name_files = [('init','/data/init.data'), ('trained', '/data/trained.data'), ('rotated', '/data/rotated.data')]
    #name_files = [('trained', '/data/trained.data'), ('rescaled', '/data/rescaled.data')]
    #name_files = [('trained', '/data/trained.data')]
    name_files = name_file_modes[args.name_file_mode]
    name_files = OrderedDict(name_files)

    print(args.output)
    d = Dispensor(args.worker_cnt, dir=args.output, single_mode=args.worker_cnt==1)
    train_loader, test_loader = yamlreader.get_loaders(train_args={'augment':True}, test_args={'shuffle':False, 'data_cnt':-1, 'load_idxs': None})
    if 'imagenet' in args.output:
        train_loader_all, test_loader_all = train_loader, test_loader
    else:
        train_loader_all, test_loader_all = yamlreader.get_loaders(train_args={'augment':False, 'shuffle':False, 'data_cnt':-1, 'load_idxs': None},
                                                                   test_args={'shuffle':False, 'data_cnt':-1, 'load_idxs': None})
    spans = OrderedDict()
    self_spans = OrderedDict()
    eigs = OrderedDict()
    dnn_spans = OrderedDict()
    ntk_learnabilities = OrderedDict()
    dnn_learnabilities = OrderedDict()
    prev_q = None
    data_cnt = args.data_cnt
    ts = ''

    max_layer = model.get_layer_cnt()
    for name, filename in name_files.items():
        state_dict = yamlreader.load_state_dict(filename)
        model.load_state_dict(state_dict)
        if 'init' not in name:
            model = model.to(device)
            init_batch_norm(model, train_loader)
            model = model.to('cpu')
        model.eval()

        print(len(train_loader.dataset))
        for i in range(max_layer):
            ys = []
            eig_funcs = []
            dnn_outs = []
            self_projections = {}
            test_cnt = 0
            if i == max_layer-1:
                idx_str = 'ast'
            else:
                idx_str = str(i)
            save_name = name + '_l' + idx_str
            km = get_kernel(model, train_loader_all, i)
            eig = np.power(km.s,2)
            info_dnn = Info(save_name + f'_dnn')
            print('check2')

            model = model.to(device)
            for x, y in test_loader_all:
                test_cnt += len(y)
                outs = model(x.to(device)).to('cpu').detach()
                if len(outs.size()) >1 and outs.size()[1] == 1:
                    outs = outs.flatten()
                dnn_outs.append(outs.numpy())
                y, label_cnt = y_transform(y, dnn_outs[-1])
                ys.append(y)
                eig_funcs.append(km.eig_function(x))
                info_dnn.add(dnn_outs[-1], ys[-1])

            base_norm = np.sqrt(test_cnt * label_cnt)
            ys = np.concatenate(ys).astype('float32')
            y_mean = np.mean(ys)
            ys -= y_mean
            ys /= np.linalg.norm(ys)
            eig_funcs = np.concatenate(eig_funcs)  -y_mean#test_cnt X p
            eig_funcs /= np.linalg.norm(eig_funcs, axis=0)
            dnn_outs = (np.concatenate(dnn_outs) -y_mean)/base_norm
            eig_funcs = smart_dim(eig_funcs)
            dnn_outs = smart_dim(dnn_outs)
            ys = smart_dim(ys)
            print(eig_funcs.shape)
            print(dnn_outs.shape)
            print(ys.shape)
            eig_funcs, r = np.linalg.qr(eig_funcs)
            print(eig_funcs[:,0])

            true_inners = np.sum(np.power(ys.T @ eig_funcs,2), axis=0)
            print(true_inners.shape)
            dnn_inners = np.sum(np.power(dnn_outs.T @ eig_funcs,2), axis=0)
            info_dnn.norm = np.linalg.norm(dnn_outs)

            true_projection = true_inners
            self_projections['dnn'] = dnn_inners / np.power(info_dnn.norm,2)

            #print(self_projections['dnn'])
            #print(np.sum(km.inner_with_eigs(),axis=0))
            dump_infos(args, info_dnn, fix_path=args.localpath)
            dump(eig, true_projection, self_projections, save_name, ts=ts, fix_path=args.localpath)
