import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import numpy.random as random
import torch
import torch.nn as nn
from hessian import Fast_Hessian, Save_Hessian, Kernel_Machine_Last
from torch.distributions.exponential import Exponential
from torch.distributions.normal import Normal
from data_processor import change_loader2
from train_package.train2 import train_loop, init_batch_norm
from train_package.loss import KLLoss2, MSE_Loss2
from save_load import YamlReader
from train_package import model as model_package
from functools import partial
import os, time
import argparse
import inspect
import yaml
from datetime import datetime
from data_processor import get_loader
from executor import Dispensor, RangeSampler, ChopSampler, ListSampler
from functorch import compile
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
class Info():
    def __init__(self, filename):
        self.filename = filename
        self.cnt = 0
        self.acc = 0
        self.loss = 0
        self.norm = 0
        self.cka = 0
        self.nc = 0
        self.lazy = 0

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
             'norm': float(self.norm),
             'cka': float(self.cka),
             'nc': float(self.nc),
             'lazy': float(self.lazy)
             }
        print(self.acc, self.cnt)
        return d

def dump(eig, true_projection, self_projections, ratios, probs, data_eigs, weight_ratio, name, ts='', dump_path=None):
    if dump_path is None:
        dump_path = f'{args.loadpath[:-6]}'
    np.save(f'{dump_path}/{name}_eig{ts}', eig)
    np.save(f'{dump_path}/{name}_tp{ts}', true_projection)
    np.save(f'{dump_path}/{name}_ratios{ts}', ratios)
    np.save(f'{dump_path}/{name}_probs{ts}', probs)
    np.save(f'{dump_path}/{name}_data_eig{ts}', data_eigs)
    np.save(f'{dump_path}/{name}_weight{ts}', weight_ratio)

    for suffix, sp in self_projections.items():
        np.save(f'{dump_path}/{name}_{suffix}{ts}', sp)

def dump_infos(args, dump_path, *infos):
    if dump_path is None:
        dump_path = f'{args.loadpath[:-6]}'
    for info in infos:
        with open(f"{dump_path}/{info.filename}.yaml", 'w') as f:
            yaml.dump(info.get(), f, default_flow_style=False)

def get_kernel(model, data):
    model.eval()
    km = Kernel_Machine_Last(model, data, layer_idx=-1)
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
    mat2/= np.expand_dims(np.linalg.norm(mat2,axis=0),0)
    u, s, v = np.linalg.svd(mat2, full_matrices=False)
    mat2 = u[:,:-1]
    #mat2 = u[:,:]
    print(mat2.shape)
    print(s)
    top = np.sum(np.power(mat1.T@mat2,2))
    bot = np.linalg.norm(mat1.T@mat1) * np.linalg.norm(mat2.T@mat2)
    return top/bot

def cka_raw_raw(mat1,mat2):
    #mat must be nXp or nXc
    center(mat1)
    center(mat1.T)
    center(mat2)
    center(mat2.T)
    print(mat2.shape)
    top = np.trace(mat1@mat2)
    bot = np.linalg.norm(mat1) * np.linalg.norm(mat2)
    return (top/bot).item()

def nc_measure(mats):
    class_means = []
    for i, mat in enumerate(mats):
        class_means.append(np.mean(mat,axis=0))
        mats[i] -= class_means[-1]

    global_mean = np.mean(np.array(class_means), axis=0)
    print(global_mean.shape)
    out_class_var = 0
    for class_mean in class_means:
        v = (class_mean - global_mean).flatten()
        out_class_var += np.outer(v,v)
    out_class_var /= len(class_means)
    print(np.trace(out_class_var))
    #exit()
    in_class_var = 0
    #for mat in mats:
    #    in_class_var += mat.T@mat
    #for mat in mats:
    #    in_class_var += np.dot(mat.T,mat)
    for mat in mats:
        for vec in mat:
            in_class_var += np.outer(vec,vec)
    print(in_class_var.shape)
    in_class_var /= len(mats)*len(mats[0])
    print('nc', np.trace(in_class_var))
    print(len(mats)*len(mats[0]))
    #print(np.trace(np.linalg.pinv(out_class_var + 1e-6*np.eye(len(out_class_var)))@in_class_var))
    print(np.trace(np.linalg.pinv(out_class_var)@in_class_var))
    #exit()
    #return np.trace(np.linalg.pinv(out_class_var+ 1e-4*np.eye(len(out_class_var)))@in_class_var).item()
    return np.trace(in_class_var).item()

def get_cka(feature_matrix, dnn_out_matrix):
    #u, s, v = np.linalg.svd(dnn_out_matrix, full_matrices=False)
    return cka_from_raw(feature_matrix, dnn_out_matrix)

def get_norm(model):
    val = 0
    with torch.no_grad():
        for p in model.parameters():
            val += torch.sum(torch.pow(p,2)).detach().item()
    return val

def dump_epoch(model, train_loader, test_loader, epoch, path=None, init_kernel=None):
    model.eval()

    ys = []
    eig_funcs = []
    ntk_outs = []
    dnn_outs = []
    self_projections = {}
    test_cnt = 0
    print(len(train_loader.dataset))
    km = get_kernel(model, change_loader2(train_loader, data_cnt=len(train_loader.dataset)))
    #km.train_function()

    eig = np.power(km.s, 2)
    info_dnn = Info(f'{epoch}_last_dnn')
    print(km.ratios)
    print('check2')

    #weight = model.last().weight.cpu().detach().numpy().T
    #weight_ratio = np.linalg.norm(km.v@weight, axis=1)
    weight_ratio = 1

    feature_matrix = []
    for x, y in test_loader:
        test_cnt += len(y)
        x = x.to(device)
        outs = model(x).to('cpu').detach()
        feature_matrix.append(model.until_layer(x).flatten(1).to('cpu').detach().numpy())
        if len(outs.size()) > 1 and outs.size()[1] == 1:
            outs = outs.flatten()
        dnn_outs.append(outs.numpy())
        y, label_cnt = y_transform(y, dnn_outs[-1])
        ys.append(y)
        eig_funcs.append(km.eig_function(x))
        info_dnn.add(dnn_outs[-1], ys[-1])

    if label_cnt == 99:
        label_cnt = 97

    base_norm = np.sqrt(test_cnt * label_cnt)
    if label_cnt == 97:
        ys = np.concatenate(ys).astype('float32')[:,:-2]
    else:
        ys = np.concatenate(ys).astype('float32')
    #y_mean = np.mean(ys)
    #ys -= y_mean
    y_mean = 0
    ys /= np.linalg.norm(ys)
    eig_funcs = np.concatenate(eig_funcs) - y_mean  # test_cnt X p
    eig_funcs /= np.linalg.norm(eig_funcs, axis=0)
    if label_cnt == 97:
        dnn_outs = (np.concatenate(dnn_outs)[:,:-2] - y_mean) / base_norm
    else:
        dnn_outs = (np.concatenate(dnn_outs) - y_mean) / base_norm
    feature_matrix = np.concatenate(feature_matrix)
    cka = get_cka(feature_matrix, np.copy(dnn_outs))
    print('cka', cka)
    if init_kernel is None:
        init_kernel = feature_matrix.T@feature_matrix
    lazy = cka_raw_raw(init_kernel, feature_matrix.T@feature_matrix)
    print('lazy', lazy)


    eig_funcs = smart_dim(eig_funcs)
    dnn_outs = smart_dim(dnn_outs)
    ys = smart_dim(ys)

    print(eig_funcs.shape)
    print(dnn_outs.shape)
    print(ys.shape)
    eig_funcs, r = np.linalg.qr(eig_funcs)
    np.save('dummy', eig_funcs)
    print('constant inner:', np.power(np.sum(eig_funcs[:, 0]) / np.sqrt(test_cnt), 2))
    print('checker inner:', np.power(np.sum(eig_funcs[:, 1]) / np.sqrt(test_cnt), 2))

    true_inners = np.sum(np.power(ys.T @ eig_funcs, 2), axis=0)
    dnn_inners = np.sum(np.power(dnn_outs.T @ eig_funcs, 2), axis=0)
    info_dnn.norm = get_norm(model)
    info_dnn.cka = 1-cka
    info_dnn.lazy = lazy

    true_projection = true_inners
    self_projections['dnn'] = dnn_inners / np.power(np.linalg.norm(dnn_outs), 2)

    mat = []
    for x, y in train_loader:
        y, label_cnt = y_transform(y, np.expand_dims(dnn_outs[-1],0))
        mat.append(y)
    mat = np.concatenate(mat)
    data_eigs = np.power(np.linalg.svd(mat, compute_uv=False),2)


    label_cnt = ys.shape[1]
    if label_cnt == 99:
        label_cnt = 97
    nc_mats = [ [] for _ in range(label_cnt)]
    for x, y in train_loader:
        test_cnt += len(y)
        x = x.to(device)
        x = model.until_layer(x).flatten(1).to('cpu').detach().numpy()
        class_indices = y.argmax(dim=1)  # Convert one-hot to class index
        for i, val in enumerate(x):
            cls = class_indices[i].item()
            nc_mats[cls].append(val)
    nc_mats = [np.array(nc_mat) for nc_mat in nc_mats]
    nc = nc_measure(nc_mats)
    print('nc', nc)
    info_dnn.nc = nc

    if yamlreader.trs.get('uneven_dict') is not None:
        probs = list(yamlreader.trs['uneven_dict'].values())
        probs = np.array([float(prob) for prob in probs])
        probs /= np.sum(probs)
    else:
        probs = np.ones(int(label_cnt))/label_cnt

    dump_infos(args, path, info_dnn)
    dump(eig, true_projection, self_projections, km.ratios, probs, data_eigs, weight_ratio, f'{epoch}_last', dump_path=path)
    return init_kernel

def get_acc(model, train_loader, test_loader):
    accs = 0
    cnts = 0
    for x, y in train_loader:
        acc, cnt = m.acc(model(x), y)
        accs += acc
        cnts += cnt
    train_acc = accs/cnts
    print('train', accs / cnts)

    accs = 0
    cnts = 0
    for x, y in test_loader:
        acc, cnt = m.acc(model(x), y)
        accs += acc
        cnts += cnt
    print('test', accs / cnts)
    test_acc = accs/cnts

    return train_acc, test_acc

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.getcwd())
    parser.add_argument("-n", "--worker_cnt", help="worker_cnt", type=int, default=1)
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/resnet_mnist_mse_10c_full_bestsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_tanh5_mnist_mse_10c_1000_adam001_small_signal.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/resnet_pool_cifar100_mse_100c_full_bestsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_mnist_wyart_alpha6.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/resnet_cifar100_mse_100c_full_bestsgd.yaml')
    parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_mnist_decay.yaml')



    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/cnn_mnist_mse_last_alpha100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/cnn_mnist_mse_image.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/narrow_resnet_cifar10_mfr.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/cnn_mnist_mse.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/coat2_cifar100_mse_100c_full_bestsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_mnist_mse_10c_full_adam001_d5.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_mnist_mse_10c_unbalance2.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_linear_mnist_mse_10c_full_bestsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_cifar10_mse_10c_full_adam001_layer_mul.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_cifar10_mse_10c_full_adam001_width10000_smalllr.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_cifar10_mse_10c_full_bestsgd_deeper.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/fcn_mnist_784_mse_10c_full_bestsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/cnn_mnist_mse.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_batchnorm_cifar10_mse_10c_full_adam001.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_simple_cifar10_mse_10c_full_adam.yaml')

    parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default=None)
    #parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default='data/epoch_1.data')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_tanh5_cifar10_mse_10c_full_adam001.yaml')
    args = parser.parse_args()

    #epoch_list = list(np.arange(1,10)) + list(np.arange(10,100,10)) + list(np.arange(100,1000,100)) + list(np.arange(1000,11000,1000))
    #epoch_list = [1,5,30,200]
    epoch_list = [0]

    d = Dispensor(args.worker_cnt, dir=args.output, single_mode=args.worker_cnt==1)
    #d.add(ListSampler(['', '1', '2']), 'dummy')
    d.add(ListSampler(['5','6','7']), 'dummy')
    #d.add(ListSampler(['5','6','7']), 'dummy')
    #d.add(ListSampler(['']), 'dummy')
    #d.add(ListSampler([10,50,100,500,1000]), 'batch_size')

    for d_args in d:
        yamlreader = YamlReader(args.output, args.yamlpath)
        print(args.yamlpath)
        saver = yamlreader.get_saver(0)

        m = MSE_Loss2()
        model = yamlreader.get_model('cpu')
        print(model)
        #with torch.no_grad():
        #    model.last().p.weight /= 5
        #with torch.no_grad():
        #    model.seq[-1].p.weight *= 0.001
        if args.loadpath is not None:
            print('!!!!LOADING!!!!!')
            print(args.loadpath)
            state_dict = yamlreader.load_state_dict(args.loadpath)
            model.load_state_dict(state_dict)

        optimizer = yamlreader.get_opt(model)
        train_loader, test_loader = yamlreader.get_loaders()
        loop_kwargs = yamlreader.get_loop_kwargs()
        train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': 0.0, 'te_acc': 0.0, 'tr_loss': 0.0,
                      'te_loss': 0.0}
        #init_batch_norm(model, train_loader)
        saver.save(model, device, train_info, the_base=False, name='init')
        yamlreader.dump()
        final_epochs = loop_kwargs['epochs']
        #loop_kwargs['epochs'] =1
        #print(loop_kwargs['scheduler_max_epoch'])
        dir_path = 'data/' + d_args['dummy'] + args.yamlpath.split('/')[-1][:-5]
        dir = os.makedirs(dir_path, exist_ok=True)
        init_kernel = dump_epoch(model, train_loader, test_loader, 0, path=dir_path)

        report = train_loop(model, train_loader, test_loader, optimizer, report=True,
                            saver=saver, save_epochs=epoch_list,**loop_kwargs)

        d.print_(*report, report=True)

        train_info = {'run_idx': 0, 'epochs': final_epochs, 'tr_acc': report[-1][0], 'te_acc': report[-1][1], 'tr_loss': report[-1][2],
                      'te_loss': report[-1][3]}

        model = model.to('cpu')
        #saver.save(model, device, train_info, the_base=True)

        saver.save(model, device, train_info, the_base=False, name='trained')
        #train_loader, test_loader = yamlreader.get_loaders(train_args={'data_cnt':-1, 'load_idxs': None})
        dump_epoch(model, train_loader, test_loader, 'trained', path=dir_path, init_kernel=init_kernel)