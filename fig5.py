import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import numpy.random as random
import torch
import torch.nn as nn
from hessian import Fast_Hessian, Save_Hessian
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
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

def center(mat):
    print(mat.shape)
    mat -= np.ones([1,mat.shape[0]])@mat/(mat.shape[0])

def cka_from_raw(mat1,mat2):
    #mat must be nXp or nXc
    center(mat1)
    center(mat2)
    mat2/= np.expand_dims(np.linalg.norm(mat2,axis=0),0)
    print(mat2.shape)
    if len(mat2.shape) > 1:
        u, s, v = np.linalg.svd(mat2, full_matrices=False)
        mat2 = u[:,:-1]
    else:
        s = [1]
    print(mat2.shape)
    print(s)
    top = np.sum(np.power(mat1.T@mat2,2))
    bot = np.linalg.norm(mat1.T@mat1) * np.linalg.norm(mat2.T@mat2)
    return top/bot

def get_cka(feature_matrix, dnn_out_matrix):
    #u, s, v = np.linalg.svd(dnn_out_matrix, full_matrices=False)
    return cka_from_raw(feature_matrix, dnn_out_matrix)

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

def calculate_cka(model, test_loader):
    model.eval()

    ys = []
    dnn_outs = []
    test_cnt = 0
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

    base_norm = np.sqrt(test_cnt * label_cnt)
    ys = np.concatenate(ys).astype('float32')
    y_mean = 0
    ys /= np.linalg.norm(ys)
    dnn_outs = (np.concatenate(dnn_outs) - y_mean) / base_norm
    feature_matrix = np.concatenate(feature_matrix)
    cka = get_cka(feature_matrix, np.copy(dnn_outs))
    print('cka', cka)
    return cka

def get_info(model, data, y_raw):
    H = Fast_Hessian(model, data, toprob='Gaussian',device='cpu')
    eigs, u, v = H.get_full_eigen(vectors=True)
    n = len(data)
    true_params = np.abs(u.T@y_raw)
    return eigs, np.abs(true_params)

def plot_eig_func(model, data):
    #'''
    y_raw = []
    for x, y in data:
        y_raw.append(y.float().numpy())
    y_raw = np.concatenate(y_raw)
    eigs, true_params = get_info(model, data, y_raw)
    return eigs, true_params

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
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_mnist_mse_10c_full_adam001.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_deep_cifar10_mse_10c_full_adam001.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_cifar10_mse_trained_n100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_cifar10_mse_trained_wide_n100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_cifar10_mse_10c_2000_adam001.yaml')
    parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fig3_1.yaml')

    #parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default='data/trained.data')
    parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default=None)
    parser.add_argument("-r", "--repeats", help="repeats", type=int, default=5)
    #parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default='data/aligned.data')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_tanh5_cifar10_mse_10c_full_adam001.yaml')
    args = parser.parse_args()

    d = Dispensor(args.worker_cnt, dir=args.output, single_mode=args.worker_cnt==1)
    #data_cnts = np.array([100,200])
    if '100' in args.yamlpath:
        data_cnts = np.array([1000,2000,3000,4000,6000,7000,8000,9000,10000,20000,50000])
    else:
        data_cnts = np.array([100,200,300,400,600,700,800,900,1000,2000,3000,4000,6000,7000,8000,9000,10000,20000,50000])
    #d.add(ListSampler([100,500,1000,5000,10000]), 'data_cnt')
    #d.add(ListSampler([100,200,300,400,600,700,800,900,1000,2000,3000,4000,6000,7000,8000,9000,10000,20000]), 'data_cnt')
    d.add(ListSampler(data_cnts), 'data_cnt')
    d.add(ListSampler(np.arange(args.repeats)), 'repeats')
    #d.add(ListSampler([10,50,100,500,1000]), 'batch_size')
    accs = {}
    losses = {}
    ckas = {}

    for d_args in d:
        yamlreader = YamlReader(args.output, args.yamlpath)
        print(args.yamlpath)
        saver = yamlreader.get_saver(0)

        m = MSE_Loss2()
        model = yamlreader.get_model('cpu')
        #with torch.no_grad():
        #    model.seq[-1].p.weight *= 0.001
        if args.loadpath is not None:
            print('!!!!LOADING!!!!!')
            print(args.loadpath)
            state_dict = yamlreader.load_state_dict(args.loadpath)
            model.load_state_dict(state_dict)

        optimizer = yamlreader.get_opt(model)
        train_loader, test_loader = yamlreader.get_loaders(train_args={'data_cnt': d_args['data_cnt']})
        #train_loader, test_loader = yamlreader.get_loaders()
        loop_kwargs = yamlreader.get_loop_kwargs()
        train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': 0.0, 'te_acc': 0.0, 'tr_loss': 0.0,
                      'te_loss': 0.0}
        #init_batch_norm(model, train_loader)
        yamlreader.dump()
        final_epochs = loop_kwargs['epochs']
        #loop_kwargs['epochs']=2
        model.to(device)
        tr_acc, te_acc, tr_loss, te_loss = train_loop(model, train_loader, test_loader, optimizer,
                                                      **loop_kwargs)
        cka = calculate_cka(model, test_loader)
        del train_loader
        del test_loader
        del model
        if d_args['data_cnt'] not in accs:
            accs[d_args['data_cnt']] = []
        if d_args['data_cnt'] not in losses:
            losses[d_args['data_cnt']] = []
        if d_args['data_cnt'] not in ckas:
            ckas[d_args['data_cnt']] = []
        accs[d_args['data_cnt']].append(te_acc)
        losses[d_args['data_cnt']].append(te_loss)
        ckas[d_args['data_cnt']].append(cka)

    np.save(f'{args.output}/data/data_cnts', data_cnts)
    accs_arr = []
    losses_arr = []
    ckas_arr = []
    for data_cnt in data_cnts:
        accs_arr.append(np.array(accs[data_cnt]))
        losses_arr.append(np.array(losses[data_cnt]))
        ckas_arr.append(np.array(ckas[data_cnt]))
    accs_arr = np.array(accs_arr)
    losses_arr = np.array(losses_arr)
    np.save(f'{args.output}/data/test_accs', accs_arr)
    np.save(f'{args.output}/data/test_losses', losses_arr)
    np.save(f'{args.output}/data/ckas', ckas_arr)

