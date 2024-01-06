from src.test_module_replace import get_pref, dump_feature_matrix, get_named_modules, Forward_Features, dump_pref_from_feature_dump
from examples.example_utils import  download_weights
from src.plot_single_layer import plot_from_alignment_dump
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.utils.data as data_utils
import os, time
import argparse
from collections import OrderedDict
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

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

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/cnn_mnist_mse.yaml')
    parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default=None)
    args = parser.parse_args()
    # prepare trained model, train dataset, test dataset
    model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', num_classes=10)
    train_loader, test_loader = get_loaders(args)

    model.load_state_dict(download_weights())
    # specify the layer of interest
    # For ResNet, module name linear is the last layer, and forward features that are input of the linear layer will be plotted
    #dump_feature_matrix(model, train_loader, module_names='fc', dump_path='./data', direction='Forward_Features')
    #print(model)

    #print(get_pref(model, train_loader, test_loader, module_name='fc', warmup=False))

    #dump_feature_matrix(model, train_loader, test_loader, module_names=['fc','layer4.1.conv2'], dump_path='data/temp', warmup=False)
    dump_pref_from_feature_dump('data/temp', module_names=None, warmup=False)
    name_path_dict = {'init': 'data/temp', 'trained': 'data/temp'}
    plot_from_alignment_dump(name_path_dict, module_name, plot_path='../')
