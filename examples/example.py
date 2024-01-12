from src.test_module_replace import get_pref, dump_feature_matrix, get_named_modules, Forward_Features, dump_pref_from_feature_dump
from src.plot_single_layer import plot_from_alignment_dump
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.utils.data as data_utils
import os, time
import argparse
from copy import deepcopy
from collections import OrderedDict
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#print(device)

def get_loaders(args, data_cnt=1000):

    indices = torch.arange(10000)
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root='./dataset', train=True, download=True, transform=transform_train)
    trainset = data_utils.Subset(trainset, np.arange(data_cnt))
    train_loader = torch.utils.data.DataLoader(
        trainset, batch_size=128, shuffle=True, num_workers=1)

    testset = torchvision.datasets.CIFAR10(
        root='./dataset', train=False, download=True, transform=transform_test)
    testset = data_utils.Subset(testset, np.arange(data_cnt))
    test_loader = torch.utils.data.DataLoader(
        testset, batch_size=128, shuffle=False, num_workers=1)

    return train_loader, test_loader


def train_model(model, train_loader, test_loader):
    init_model = deepcopy(model)
    model.to(device)

    print('training model')
    opt = torch.optim.SGD(model.parameters(), lr= 0.05, momentum=0.9,weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=60, gamma=0.2)
    criterion = torch.nn.MSELoss()
    for epoch in range(200):
        cnt = 0
        acc = 0
        model.train()
        for x,y in train_loader:
            y = y.to(device)
            logit = model(x.to(device))
            cnt += y.numel()
            acc += (torch.topk(logit, 1)[1].flatten() == y.flatten()).sum().item()
            loss = criterion(logit, torch.nn.functional.one_hot(y, num_classes=10) - 0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        scheduler.step()
        tr_acc = acc/cnt * 100
        cnt = 0
        acc = 0
        model.eval()
        with torch.no_grad():
            for x,y in test_loader:
                y = y.to(device)
                logit = model(x.to(device))
                cnt += y.numel()
                acc += (torch.topk(logit, 1)[1].flatten() == y.flatten()).sum().item()
        te_acc = acc/cnt * 100
        print(f'epoch {epoch}: train acc: {tr_acc: 2.1f}, test acc: {te_acc: 2.1f}')

    return init_model, model

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--loadpath", help="loadfile path", type=str, default=None)
    parser.add_argument("-p", "--plot_only", help="plot from already existing measures", type=bool, default=True)
    parser.add_argument("-f", "--from_feature", help="plot from already existing features", type=bool, default=False)
    args = parser.parse_args()

    # this example will compare a model at initialization and after training.
    # The information will be dumped in the following dirs
    name_path_dict = OrderedDict([('init', 'data/resnet_init'), ('trained', 'data/resnet_trained')])

    if not args.plot_only:
        # prepare model, train dataset, test dataset
        model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', num_classes=10)
        train_loader, test_loader = get_loaders(args)

        if not args.from_feature:
            # prepare initial and untrained model
            if args.loadpath is None:
                # train model
                initial_model, trained_model = train_model(model, train_loader, test_loader)
            else:
                initial_model = model.clone()
                model.load_state_dict(torch.load(args.loadpath))
                trained_model = model

            for name, model in zip(name_path_dict.keys(), [initial_model, trained_model]):
                # dump_feature_matrix will dump the input features of the given module_name in the dump_path.
                # For ResNet18, "fc" is the module name of last linear layer, and the features of the last layer will be dumped.
                print(f'dumping feature matrix of {name}')
                dump_feature_matrix(model, train_loader, test_loader, module_names='fc',
                                    dump_path=name_path_dict[name])

        for name, model in zip(name_path_dict.keys(), [initial_model, trained_model]):
            print(f'calculating three measurse for {name}')
            # dump_pref_from_feature_dump will calculate the projection measures from the feature dump in dump_path
            # and dump the information in the dump path.
            dump_pref_from_feature_dump(name_path_dict[name], module_names='fc')

    #the filename will be given as {module_name}_{first key in name_path_dict}_{second key in name_path_dict}.png in the plot_path.
    plot_from_alignment_dump(name_path_dict, module_name='fc', plot_path='../plot', xlim=20, log=True)
