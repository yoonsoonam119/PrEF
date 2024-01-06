from test_module_replace import dump_pref, dump_feature_matrix, get_named_modules, Forward_Features, NTK, Forward_Kernel
import numpy as np
import torch
import torch.nn as nn
from save_load import YamlReader
import os, time
import argparse
from collections import OrderedDict
from train_package.train2 import train_loop
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

def norm_ratio(phi_in, weight, average=True):
    if average:
        phi_in -= np.mean(phi_in,axis=0)
        #weight -= np.mean(weight,axis=0)
    base_norm = np.linalg.norm(phi_in)
    q,r =np.linalg.qr(weight.T)
    #q \in d_in \times d_out
    new_norm = np.linalg.norm((phi_in@q)@(q.T))
    return new_norm/base_norm, new_norm, base_norm

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.getcwd())
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/fcn_simple_mnist_mse_10c_full_adam.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/fcn_small_mnist_mse_10c_full_bestsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/cnn_ard_cifar10_mse_10c_trained_n100.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/chris_cifar10_1024_3_10000.yaml')
    parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/chris_cifar10_100_3_10000.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/resnet_ard_large_cifar10_mse_10c_full_bestsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/resnet_cifar10_mse_10c_full_bestsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/fcn_mnist_784_mse_10c_full_bestsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/cnn_mnist_mse.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/resnet_ard_cifar10_mse_10c_full_bestsgd.yaml')
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='../kernel_from_dnn/yamls/resnet_cifar10_mse_10c_full_bestsgd.yaml')
    parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default=None)
    parser.add_argument("-m", "--mode", help="mode", type=str, default='load')
    parser.add_argument("-d", "--data_cnt", help="data_cnt", type=int, default=10)
    parser.add_argument("-b", "--batch_size", help="batch_size", type=int, default=100)
    parser.add_argument("-e", "--exp_name", help="exp_name", type=str, default='')
    parser.add_argument("-t", "--name_file_mode", help="name_file_mode", type=int, default=4)
    parser.add_argument("-f", "--feature_cut", help="feature_cut", type=int, default=10000)
    args = parser.parse_args()

    yamlreader = YamlReader(args.output, args.yamlpath)
    model = yamlreader.get_model()
    #model = yamlreader.get_model(update_args={'nonlin':'ReLU'})
    #teacher = None if args.teacher == 0 else torch.jit.load(args.output + '/data/teacher.pt', device)
    name_file_modes = [
        [('1', '/data/epoch_1.data')],
        [('30', '/data/epoch_30.data')],
        [('init', '/data/init.data'),('1', '/data/epoch_1.data'),('5', '/data/epoch_5.data'),('trained', '/data/trained.data')],
        [('trained', '/data/trained.data')],
        [('init', '/data/init.data')],
    ]
    name_files = name_file_modes[args.name_file_mode]
    name_files = OrderedDict(name_files)

    print(args.output)
    train_loader, test_loader = yamlreader.get_loaders(train_args={'augment':False, 'data_cnt': args.data_cnt, 'batch_size':args.batch_size},
                                                       test_args={'shuffle':False, 'data_cnt':-1, 'load_idxs': None, 'batch_size':args.batch_size})
    if 'imagenet' in args.output:
        train_loader_all, test_loader_all = train_loader, test_loader
    else:
        train_loader_all, test_loader_all = yamlreader.get_loaders(train_args={'augment':False, 'shuffle':False, 'data_cnt':args.data_cnt, 'load_idxs': None, 'batch_size': args.batch_size},
                                                                   test_args={'shuffle':False, 'data_cnt':-1, 'load_idxs': None, 'batch_size': args.batch_size})

    for name, filename in name_files.items():
        print(filename)
        if name != 'init':
            state_dict = yamlreader.load_state_dict(filename)
            model.load_state_dict(state_dict)
    module_names = get_named_modules(model)
    module_dict = dict(model.named_modules())
    #print(module_dict)
    loop_kwargs = yamlreader.get_loop_kwargs()
    loop_kwargs['epochs'] = 0
    #train_loop(model, train_loader, test_loader,  optimizer=torch.optim.SGD(model.parameters(), lr=0.1), **loop_kwargs)
    if args.mode == 'dump':
        dump_feature_matrix(model, train_loader, module_names=['linear'], warmup=False, dump_path=args.output)
        train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': 0.0, 'te_acc': 0.0, 'tr_loss': 0.0,
                      'te_loss': 0.0}
        saver = yamlreader.get_saver(0)
        saver.save(model, torch.device('cpu'), train_info, the_base=True)
        exit()
    elif args.mode == 'load':
        state_dict = yamlreader.load_state_dict('base.data')
        model.load_state_dict(state_dict)
        fk = Forward_Kernel(model, train_loader, module_names=['linear'], warmup=False, device='cpu', load_features=True, dump_path=args.output)
    elif args.mode == 'all':
        fk = Forward_Kernel(model, train_loader, module_names=['linear'], warmup=False, device='cpu')
    #fk = Forward_Kernel(model, train_loader, module_names=['seq.13.p'], warmup=False, device='cpu')
    #fk = Forward_Kernel(model, train_loader, module_names=['seq.3.p'], warmup=True, device='cpu')
    np.save('data/weight_ratios', fk.weight_ratios)
    train_loop(fk, train_loader, test_loader,  optimizer=torch.optim.SGD(model.parameters(), lr=0.1), **loop_kwargs)
    exit()
    #print(module_dict['seq.0'])
    #exit()
    dump_pref(model, train_loader, dump_path='./data', direction='Backward_Features')
    #dump_feature_matrix(model, train_loader, module_names=['linear'], dump_path='./data')

    train_loop(model, train_loader, test_loader, optimizer=torch.optim.SGD(model.parameters(), lr=0.1), **loop_kwargs)
