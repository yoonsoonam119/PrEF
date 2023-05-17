import numpy as np
import torch
import torch.nn as nn
from src import PrEF
from src import train_loop
from src import YamlReader
import os, time
import argparse
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.getcwd())
    parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='yamls/vgg_cifar10_mse_10c_full_bigsgd.yaml')
    parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default=None)
    args = parser.parse_args()

    epoch_list = [1,5,10,30,100,200,800]

    yamlreader = YamlReader(args.output, args.yamlpath)
    print(args.yamlpath)
    saver = yamlreader.get_saver(0)

    model = yamlreader.get_model('cpu')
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
    saver.save(model, device, train_info, the_base=False, name='init')
    yamlreader.dump()
    final_epochs = loop_kwargs['epochs']

    tr_acc, te_acc, tr_loss, te_loss = train_loop(model, train_loader, test_loader, optimizer,
                                                  saver=saver, save_epochs=epoch_list,**loop_kwargs)
    train_info = {'run_idx': 0, 'epochs': final_epochs, 'tr_acc': tr_acc, 'te_acc': te_acc, 'tr_loss': tr_loss,
                  'te_loss': te_loss}

    model = model.to('cpu')
    saver.save(model, device, train_info, the_base=False, name='trained')