import numpy as np
import torch
from src import PrEF
from src import init_batch_norm
import argparse
import os
from src import YamlReader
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

def get_pref(model, data, layer_idx):
    model.eval()
    return PrEF(model, data, device=device, layer_idx=layer_idx)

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

def dump(eig, true_projection, self_projection, save_path, save_name):
    np.save(os.path.join(save_path, f"{save_name}_eig"), eig)
    np.save(os.path.join(save_path, f"{save_name}_tp"), true_projection)
    np.save(os.path.join(save_path, f"{save_name}_dnn"), self_projection)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--data_cnt", help="number of datapoints to use for PrEF", type=int, default=-1)
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.getcwd())
    parser.add_argument("-t", "--name_file_mode", help="name_file_mode", type=int, default=3)
    parser.add_argument("-l", "--layerwise", help="PrEF for layerwise", type=bool, default=False)
    parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, required=True)
    args = parser.parse_args()

    yamlreader = YamlReader(args.output, args.yamlpath)
    model = yamlreader.get_model()
    name_file_modes = [
        [('init', 'init.data')],
        [('trained', 'trained.data')],
        [('trained', 'trained.data'), ('init', 'init.data')],
        [('trained', 'trained.data'), ('init', 'init.data'), ('5', 'epoch_5.data'), ('1', 'epoch_1.data')],
    ]
    name_files = name_file_modes[args.name_file_mode]
    name_files = OrderedDict(name_files)

    print(args.output)
    train_loader, test_loader = yamlreader.get_loaders(train_args={'augment':True, 'data_cnt': args.data_cnt}, test_args={'shuffle':False, 'load_idxs': None})
    spans = OrderedDict()
    self_spans = OrderedDict()
    eigs = OrderedDict()
    dnn_spans = OrderedDict()
    data_cnt = args.data_cnt

    if args.layerwise:
        layer_iters = range(model.get_layer_cnt())
    else:
        layer_iters = [-1]
    for name, filename in name_files.items():
        state_dict = yamlreader.load_state_dict(filename)
        model.load_state_dict(state_dict)
        if 'init' not in name:
            model = model.to(device)
            init_batch_norm(model, train_loader)
            model = model.to('cpu')
        model.eval()

        for i in layer_iters:
            ys = []
            eig_funcs = []
            dnn_outs = []
            self_projections = {}
            test_cnt = 0
            if i == layer_iters[-1]:
                idx_str = 'ast'
            else:
                idx_str = str(i)
            save_name = name + '_l' + idx_str
            pref = get_pref(model, train_loader, i)
            eig = np.power(pref.s,2)
            tps, sps = pref.project(test_loader, device)
            dump(eig, tps, sps, yamlreader.saver.save_path, save_name)
