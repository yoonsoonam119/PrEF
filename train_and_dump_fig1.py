import numpy as np
import torch
import torch.nn as nn
from src import train_loop
from src import YamlReader
from models import FCN
import os, time
import argparse
import yaml
from src import PrEF
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

def dump(true_projection, self_projections, eig, d, dump_path, name, init_kernel= None, ts=''):
    #dump_path = f'{args.output}/data/{args.exp_name}/'
    print(dump_path)
    np.save(f'{dump_path}/{name}_eig{ts}', eig)
    np.save(f'{dump_path}/{name}_tp{ts}', true_projection)
    np.save(f'{dump_path}/{name}_dnn', self_projections)

    with open(f"{dump_path}/{name}_dnn.yaml", 'w') as f:
        yaml.dump(d, f, default_flow_style=False)


def dump_infos(args, *infos, fix_path=None):
    if fix_path is not None:
        dump_path = fix_path
    else:
        dump_path = f'{args.output}/data/{args.exp_name}/'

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

def dump_epoch(model, train_loader, test_loader, train_info, epoch, path, init_kernel = None):

    save_name = str(epoch) + '_last'
    pref = get_pref(model, train_loader, -1)
    true_projection, self_projections, d_lr, out_norm = pref.project(test_loader, device)
    eig = np.power(pref.s, 2)
    d = {'name': '',
         'acc': train_info['te_acc'],
         'loss': train_info['te_loss'],
         'norm': out_norm.item(),
         'd_lr': d_lr.item(),
         'nc1': pref.nc1,
         'sigma_w': pref.sigma_w,
         'p_norm': pref.p_norm,
         's_init': pref.get_s_init(init_kernel)
         }
    print(d)
    init_kernel = pref.kernel
    dump(true_projection, self_projections, eig, d, path, save_name)

    return init_kernel

class MNISTWithLabelPixels(torch.utils.data.Dataset):
    def __init__(self, train=True, intensity =1.0):
        self.dataset = datasets.MNIST(
            root='/dataset',
            train=train,
            download=True,
            transform=transforms.ToTensor()
        )
        self.train = train
        self.intensity = intensity

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        # Flatten the image
        image = image.view(-1)

        # One-hot encode the label
        if self.train:
            one_hot_label = F.one_hot(torch.tensor(label), num_classes=10).float()
        else:
            one_hot_label = F.one_hot(torch.randint(high=10,size=[1]), num_classes=10).float()

        # Replace the first 10 pixels with the one-hot label
        image[:10] = one_hot_label *self.intensity

        return image, 3*F.one_hot(torch.tensor(label), num_classes=10).float()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.path.join(os.getcwd()))
    parser.add_argument("-l", "--lazy", help="lazy", type=bool, default=True)
    parser.add_argument("-r", "--repeats", help="loadfile", type=int, default=3)
    args = parser.parse_args()

    repeats = [''] + [str(x) for x in range(args.repeats -1)]

    for repeat_str in repeats:
        dir_path = 'examples/data/fig1_' +str(int(args.lazy) + 1)
        dir = os.makedirs(dir_path, exist_ok=True)
        model = FCN(start=784, middle=512, num_classes=10, frozen=args.lazy).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': 0.0, 'te_acc': 0.0, 'tr_loss': 0.0,
                      'te_loss': 0.0}

        train_loader = DataLoader(MNISTWithLabelPixels(train=True), batch_size=128, shuffle=True)
        test_loader = DataLoader(MNISTWithLabelPixels(train=False), batch_size=128, shuffle=False)
        init_kernel = dump_epoch(model, train_loader, test_loader, train_info, 'init', path=dir_path)

        report = train_loop(model, train_loader, test_loader, optimizer, epochs=100, criterion=nn.MSELoss(),
                            m=nn.Identity())

        model = model.to('cpu')
        dump_epoch(model, train_loader, test_loader, train_info, 'trained', path=dir_path, init_kernel=init_kernel)