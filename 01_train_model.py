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
from mup import set_base_shapes
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

class Kappa(nn.Module):
    def __init__(self, eigs,n):
        super(Kappa, self).__init__()
        self.n = n
        self.register_buffer('eigs', eigs, False)
        self.eigs.requires_grad=False
        self.register_parameter('kappa', nn.Parameter(self.eigs[n].clone()))
        self.opt = torch.optim.Adam(self.parameters(),lr=1e-3)

    def learn(self):
        loss = torch.pow(self.n - torch.sum(self.occupation()),2)
        while loss > 1e-5:
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            loss = torch.pow(self.n - torch.sum(self.occupation()),2)
        return

    def occupation(self):
        return self.eigs/(self.eigs + self.kappa)

    def var(self):
        return 1- torch.sum(torch.pow(self.occupation(),2))/self.n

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
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_cifar10_mse_10c_full_adam001_d10.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_mup_cifar10_mse_trained_wide_n100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/cnn_mnist_mse_trained_n100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_gaussexp_full.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_gaussexp_8000.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/little_fcn_mnist_mse_trained_n100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_mnist_mse_trained_n100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/mobilenetv2_pretrain_cifar10_mse_trained_n100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_mnist_mse_trained_n100_slow_train.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_tanh_mnist_mse_trained_n100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_tanh5_mnist_mse_trained_n100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_tanh5_mnist_mse_10c_1000_adam001.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/resnet_cifar10_mse_10c_full_nobatch_large_lr.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/resnet_cifar10_mse_10c_full_badsgd.yaml')
    parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/vgg_cifar10_mse_10c_full_bigsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/resnet_cifar10_image_dump.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/resnet_imagenet_image_dump.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_cifar10_mse_10c_full_adam001.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_tanh5_mnist_mse_10c_1000_adam001.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/narrow_resnet_mnist_scalar_class.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/narrow_resnet_cifar10_nokaimig.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/resnet_cifar10_mse_10c_full_nobatch_large_lr.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/resnet_cifar100_mse_100c_full_noskip_large_lr.yaml')

    parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default=None)
    #parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default='data/aligned.data')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/fcn_tanh5_cifar10_mse_10c_full_adam001.yaml')
    args = parser.parse_args()

    epoch_list = [1,5,10,30,100,200,800]
    #epoch_list = np.arange(100,1000,10)
    #epoch_list = [0,1,2,3,4,5,6,7,8,9,10]
    #epoch_list = [0]

    d = Dispensor(args.worker_cnt, dir=args.output, single_mode=args.worker_cnt==1)
    d.add(ListSampler([0]), 'dummy')
    #d.add(ListSampler([10,50,100,500,1000]), 'batch_size')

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
        train_loader, test_loader = yamlreader.get_loaders()
        loop_kwargs = yamlreader.get_loop_kwargs()
        train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': 0.0, 'te_acc': 0.0, 'tr_loss': 0.0,
                      'te_loss': 0.0}
        #init_batch_norm(model, train_loader)
        saver.save(model, device, train_info, the_base=False, name='init')
        yamlreader.dump()
        final_epochs = loop_kwargs['epochs']

        tr_acc, te_acc, tr_loss, te_loss = train_loop(model, train_loader, test_loader, optimizer,
                                                      saver=saver, save_epochs=epoch_list,**loop_kwargs)
        train_info = {'run_idx': 0, 'epochs': final_epochs, 'tr_acc': tr_acc, 'te_acc': te_acc, 'tr_loss': tr_loss,
                      'te_loss': te_loss}

        model = model.to('cpu')
        saver.save(model, device, train_info, the_base=True)
        saver.save(model, device, train_info, the_base=False, name='trained')