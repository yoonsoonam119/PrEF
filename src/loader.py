import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torch
from data_processor import binarize
from data_processor.boolean import BooleanData
from data_processor.xor import XORData
from data_processor.gaussian import GaussianData, gauss_exp
from .keras_data import img_dataset
#from keras_data import img_dataset
import numpy as np
from torch.utils.data import Dataset, DataLoader, TensorDataset
import itertools
import copy
from itertools import starmap
#import os, json
#from PIL import Image

class custom_subset(Dataset):
    def __init__(self, dataset, indices, labels):
        self.dataset = torch.utils.data.Subset(dataset, indices)
        self.targets = labels
        self.saved_indices = indices

    def __getitem__(self, idx):
        image = self.dataset[idx][0]
        target = self.targets[idx]
        return (image, target)

    def __len__(self):
        return len(self.targets)

'''
class ImageNetKaggle(Dataset):
    def __init__(self, root, split):
        transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.ToTensor(),
            ]
        )
        self.samples = []
        self.targets = []
        self.transform = transform
        self.syn_to_class = {}
        with open(os.path.join(root, "imagenet_class_index.json"), "rb") as f:
                    json_file = json.load(f)
                    for class_id, v in json_file.items():
                        self.syn_to_class[v[0]] = int(class_id)
        with open(os.path.join(root, "ILSVRC2012_val_labels.json"), "rb") as f:
                    self.val_to_syn = json.load(f)
        samples_dir = os.path.join(root, "ILSVRC/Data/CLS-LOC", split)
        for entry in os.listdir(samples_dir):
            if split == "train":
                syn_id = entry
                target = self.syn_to_class[syn_id]
                syn_folder = os.path.join(samples_dir, syn_id)
                for sample in os.listdir(syn_folder):
                    sample_path = os.path.join(syn_folder, sample)
                    self.samples.append(sample_path)
                    self.targets.append(target)
            elif split == "val":
                syn_id = self.val_to_syn[entry]
                target = self.syn_to_class[syn_id]
                sample_path = os.path.join(samples_dir, entry)
                self.samples.append(sample_path)
                self.targets.append(target)
    def __len__(self):
            return len(self.samples)
    def __getitem__(self, idx):
            x = Image.open(self.samples[idx]).convert("RGB")
            if self.transform:
                x = self.transform(x)
            return x, self.targets[idx]
'''

def get_loader(datatype, data_cnt, batch_size, datapath, train=True, shuffle=False,
               binarize_labels=None,
               rand_ratio=0, rand_cnt=0, augment_prob=0, download=False, flatten=False, fix=False, y_format=None,
               split_ratio=1.0, load_idxs=None, sorted_data=False, random_dataset=0, augment=False, pixel_change=0, raw=False, mse=False, mse_multi=1):
    assert type(augment_prob) == int

    dataset_f = None
    #transforms = transforms.RandomApply(torch.nn.ModuleList([transforms.CenterCrop(10),]), p = augment_pro)
    if datatype == 'MNIST':
        #transform_list = [transforms.ToTensor(),transforms.Normalize((0.1307,), (0.3081,))]
        transform_list = [transforms.ToTensor()]
        if flatten:
            transform_list += [transforms.Lambda(lambda x: torch.flatten(x))]
        transform=transforms.Compose(transform_list)
        dataset = datasets.MNIST(datapath, train=train, download=download, transform=transform)
    elif datatype == 'MNIST_expand':
        # transform_list = [transforms.ToTensor(),transforms.Normalize((0.1307,), (0.3081,))]
        transform_list = [transforms.ToTensor()]
        if flatten:
            transform_list += [transforms.Lambda(lambda x: torch.flatten(x))]
        transform_list += [transforms.Lambda(lambda x: x.expand(3, -1, -1))]
        transform = transforms.Compose(transform_list)
        dataset = datasets.MNIST(datapath, train=train, download=download, transform=transform)
    elif datatype == 'Little_MNIST':
        transform_list = [transforms.ToTensor(), torch.nn.AvgPool2d(kernel_size=3, stride=2)]
        if flatten:
            transform_list += [transforms.Lambda(lambda x: torch.flatten(x))]
        transform=transforms.Compose(transform_list)
        dataset = datasets.MNIST(datapath, train=train, download=download, transform=transform)
    elif datatype == 'FashionMNIST':
        transform_list = [transforms.ToTensor(),transforms.Normalize((0.5,), (0.5,))]
        if flatten:
            transform_list += [transforms.Lambda(lambda x: torch.flatten(x))]
        transform=transforms.Compose(transform_list)
        dataset = datasets.FashionMNIST(datapath, train=train, download=download, transform=transform)

    elif datatype == 'Boolean':
        dataset = BooleanData(datapath, train=train)
    elif datatype == 'XOR':
        dataset = XORData(datapath, train=train)
    elif datatype == 'Gaussian':
        dataset = GaussianData(datapath, train=train)
    elif datatype == 'GaussExp':
        if data_cnt == -1:
            if train:
                dc = 50000
            else:
                dc = 10000
        else:
            dc = data_cnt
        dataset = gauss_exp(dc, train=train)
    elif datatype == 'Cifar10':
        if raw:
            transform_list =[transforms.ToTensor()]
        else:
            transform_list = [transforms.ToTensor(),transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]
        if train and augment:
            transform_list = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] + transform_list
        if flatten:
            transform_list += [transforms.Lambda(lambda x: torch.flatten(x))]
        transform=transforms.Compose(transform_list)
        dataset = datasets.CIFAR10(datapath, train=train, download=download, transform=transform)
    elif datatype == 'Cifar100':
        if raw:
            transform_list = [transforms.ToTensor()]
        else:
            transform_list = [transforms.ToTensor(),
                              transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]
        if train and augment:
            transform_list = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()] + transform_list
        if flatten:
            transform_list += [transforms.Lambda(lambda x: torch.flatten(x))]
        transform = transforms.Compose(transform_list)
        dataset = datasets.CIFAR100(datapath, train=train, download=download, transform=transform)
    elif datatype == 'imagenet':
        transform_list =[transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()]
        transform=transforms.Compose(transform_list)
        train_str = 'val'
        if train:
            train_str ='train'
        dataset = datasets.ImageFolder(f'/mnt/extraspace/hert5217/imagenet/{train_str}', transform=transform)

    else:
        assert False, 'Dataset not supported'

    if binarize_labels is not None:
        num_classes = len(binarize_labels)
        #label_table = {x:i for i,x in enumerate(binarize_labels)}
        label_table = convert_binarize_labels(binarize_labels)
        print(type(label_table))
        print(label_table)
        idx_list = []
        label_list = []

        #look at the distribution of the labels
        for idx, label in enumerate(dataset.targets):
            if isinstance(dataset.targets[idx], torch.Tensor):
                label = label.item()

            if label in label_table and (load_idxs is None or idx in load_idxs):
                #label_list = [dataset.targets[idx] for idx in idx_list]
                idx_list.append(idx)
                label_list.append(label_table[label])

        if data_cnt != -1:
            if fix:
                new_idxs = list(range(data_cnt))
            else:
                new_idxs = np.random.choice(list(range(len(idx_list))), data_cnt, replace=False)
            idx_list = [idx_list[new_idx] for new_idx in new_idxs]
            label_list = [label_list[new_idx] for new_idx in new_idxs]

    elif sorted_data:
        assert data_cnt != -1
        assert data_cnt % 10 == 0
        idxs = [[] for _ in range(10)]
        labels = [[] for _ in range(10)]
        tot_cnt = 0
        for idx, label in enumerate(dataset.targets):
            if isinstance(dataset.targets[idx], torch.Tensor):
                label = label.item()
            if len(idxs[label]) == data_cnt/10:
                continue
            idxs[label].append(idx)
            labels[label].append(label)
            tot_cnt +=1
            if tot_cnt == data_cnt:
                break

        idx_list = list(itertools.chain(*idxs))
        label_list = list(itertools.chain(*labels))
        print(idx_list)
        print(label_list)

    else:
        num_classes = 10
        if data_cnt == -1:
            idx_list = list(range(len(dataset.targets)))
            label_list = [label for label in dataset.targets]
            data_cnt = len(dataset.targets)
        elif load_idxs is not None:
            assert len(load_idxs) == data_cnt
            idx_list = load_idxs
            label_list = [dataset.targets[idx] for idx in idx_list]
        else:
            idx_list = np.random.choice(list(range(len(dataset.targets))), size=data_cnt, replace=False)
            label_list = [dataset.targets[idx] for idx in idx_list]
    dataset = custom_subset(dataset, idx_list, label_list)
    if rand_ratio > 0 or rand_cnt > 0:
        dataset = randomize(dataset, rand_ratio, rand_cnt)

    if y_format is not None:
        set_y_format(dataset, y_format)

    if split_ratio != 1.0:
        data_cnts = len(dataset.targets)
        size_a = int(data_cnts*split_ratio)
        dataset_a, dataset_b = torch.utils.data.random_split(dataset, lengths = [size_a, data_cnts - size_a])
        return DataLoader(dataset_a, batch_size=batch_size, shuffle=shuffle), DataLoader(dataset_b, batch_size=batch_size, shuffle=shuffle)

    if random_dataset > 0:
        dataset = get_random_dataset(dataset, random_dataset)

    if mse:
        dataset = mseize_dataset(dataset, multiplier=mse_multi)

    data_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    if pixel_change > 0:
        data_loader = pixel_changer(data_loader, shuffle=shuffle, n_pixel=pixel_change)

    return data_loader

def randomize(dataset, rand_ratio=0, rand_cnt = 0):
    if rand_cnt == 0:
        rand_cnt = int(rand_ratio * len(dataset))
    if isinstance(dataset.targets[0], int):
        targets = np.array(dataset.targets).astype('int')
        ttype = list
    elif isinstance(dataset.targets[0], torch.Tensor):
        targets = dataset.targets.numpy()
        ttype = torch.from_numpy
    shuffle_idxs = np.random.choice(np.arange(len(dataset)),rand_cnt, replace=False)
    shuffled_idxs = copy.deepcopy(shuffle_idxs)
    np.random.shuffle(shuffled_idxs)
    targets[np.array(shuffled_idxs).astype('int')] = targets[np.array(shuffle_idxs).astype('int')]
    dataset.targets = ttype(targets)

    '''
    for idx, label in enumerate(dataset.targets):
        if idx < rand_cnt:
            rand_val = np.random.randint(num_classes)
            if isinstance(dataset.targets[idx], int):
                dataset.targets[idx] = rand_val
            elif isinstance(dataset.targets[idx], torch.Tensor):
                dataset.targets[idx] = torch.tensor(rand_val)
    '''
    return dataset

def set_y_format(dataset, y_format):
    with torch.no_grad():
        for idx, label in enumerate(dataset.targets):
            if isinstance(dataset.targets[idx], int):
                dataset.targets[idx] = torch.LongTensor([label])
            dataset.targets[idx] = getattr(dataset.targets[idx], y_format)()

def get_class(datatype, target_label=0, max_cnt=int(1e8), train=True, shuffle=False,
              datapath='/mnt/zfsusers/yoonsoonam/data', augment_factor = 1, nte = 10000):

    if datatype == 'MNIST':
        transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.1307,), (0.3081,))])
        try:
            dataset = datasets.MNIST(datapath, train=train, download=False, transform=transform)
        except:
            dataset = datasets.MNIST(datapath, train=train, download=True, transform=transform)
    elif datatype == 'FashionMNIST':
        transform=transforms.Compose([transforms.ToTensor()])
        try:
            dataset = datasets.FashionMNIST(datapath, train=train, download=True, transform=transform)
        except:
            dataset = datasets.FashionMNIST(datapath, train=train, download=True, transform=transform)

    elif datatype == 'Boolean':
        dataset = BooleanData(datapath, train=train)
    elif datatype == 'XOR':
        dataset = XORData(datapath, train=train)
    elif datatype == 'Cifar10':
        if augment_factor==1 or not train:
            transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        elif augment_factor != 1 and train:
            transform = transforms.Compose([transforms.RandomHorizontalFlip(),
                                            transforms.ToTensor(),
                                            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])

        try:
            dataset = datasets.CIFAR10(datapath, train=train, download=False, transform=transform)
        except:
            dataset = datasets.CIFAR10(datapath, train=train, download=True, transform=transform)

    elif datatype == 'kerasMNIST':
        dataset = img_dataset(train = train, nte = int(nte), nteste = 1000, dataset = 'mnist')
    elif datatype == 'kerasCifar10':
        dataset = img_dataset(train = train, nte = int(nte), nteste = 1000, dataset = 'cifar10')
    else:
        assert False, 'Dataset not supported'

    max_target = max(dataset.targets)
    if torch.is_tensor(max_target):
        max_target = max_target.item()
    data_dist = [0 for _ in range(max_target+1)]
    idx_list = []
    #look at the distribution of the labels
    for idx, label in enumerate(dataset.targets):
        if label == target_label:
            idx_list.append(idx)

    traindataset = torch.utils.data.Subset(dataset,idx_list)
    batch_size = min(int(augment_factor*len(idx_list)), max_cnt)
    data_loader = torch.utils.data.DataLoader(traindataset, batch_size=batch_size, shuffle=False)

    return data_loader

class Loader_Dispensor():
    def __init__(self, datatype, data_cnt, batch_size, *args, **kwargs):
        self.base_loader = get_loader(datatype, data_cnt, batch_size, *args, **kwargs)
        self.args = args
        self.kwargs = kwargs
        self.datatype = datatype
        self.batch_size = batch_size
        self.dataset = self.base_loader.dataset
        self.data_cnt = data_cnt
        self.contain_idx = None

    def get_idxs(self):
        return self.base_loader.dataset.saved_indices

    def get_loader(self, cnt, strict=True, shuffle=False):
        if not strict or self.contain_idx is None:
            idx_list = list(np.random.choice(list(range(self.data_cnt)), size=cnt, replace=False))
            self.contain_idx = idx_list
        elif cnt > len(self.contain_idx):
            add_cnt = cnt - len(self.contain_idx)
            new_choice = list(set(range(self.data_cnt))- set(self.contain_idx))
            add_idx_list = list(np.random.choice(new_choice, size=add_cnt, replace=False))
            self.contain_idx += add_idx_list
        else:
            assert 0

        sub_dataset = torch.utils.data.Subset(self.dataset, self.contain_idx)
        return DataLoader(sub_dataset, batch_size=self.batch_size, shuffle=shuffle)

def extract_hard_data(model, dataloader, allow_ratio=0, cnt=-1):

    dataset = dataloader.dataset
    if dataset.saved_indices is not None:
        idx_map = lambda x: dataset.saved_indices[x]
    else:
        idx_map = lambda x: x

    n_data = dataset.__len__()

    hard_idxs = []
    labels = []
    model.eval()
    device = list(model.parameters())[0].device
    model = model.to('cpu')
    chunks = [list(range(i, min(n_data, i + 100))) for i in range(0, n_data, 100)]
    for chunk in chunks:
        x = torch.stack([dataset.__getitem__(i)[0] for i in chunk])
        y = torch.stack([dataset.__getitem__(i)[1] for i in chunk])
        logit = model(x)

        bools = torch.topk(logit, 1)[1].flatten() != y.flatten()
        for b, idx, y_ in zip(bools, chunk,y):
            if b:
                hard_idxs.append(idx)
                labels.append(y_)
            elif np.random.random() <= allow_ratio:
                hard_idxs.append(idx)
                labels.append(y_)

    new_dataset = custom_subset(dataset, hard_idxs[:cnt], labels[:cnt])
    new_loader = DataLoader(new_dataset, batch_size=dataloader.batch_size, shuffle=True)
    model.train()
    model.to(device)

    return new_loader, hard_idxs, [idx_map(x) for x in hard_idxs]

def get_random_dataset(dataset, ratio=1):
    new_labels = torch.randint(0,10, size=(dataset.__len__(),))
    new_data = []
    new_targets= []
    d= {}
    for label in torch.arange(0,10):
        d[label.item()] = torch.nn.functional.one_hot(label, num_classes=10).float()

    for idx in range(dataset.__len__()):
        if idx > int(ratio*dataset.__len__()):
            y = torch.randint(low=0,high=10, size=(1,))
        else:
            y = dataset.dataset[idx][1]

        if not isinstance(y, int):
            y = y.item()
        #y = new_labels[idx].item()

        data = dataset.dataset[idx][0].clone()
        new_data.append(data.put_(torch.arange(0,10),d[y]))
        new_targets.append(y)

    new_data = torch.stack(new_data)
    new_targets = torch.LongTensor(new_targets)
    #dataset = TensorDataset(new_data, new_labels)
    dataset = TensorDataset(new_data, new_targets)

    return dataset

def mseize_dataset(dataset, average=True, multiplier=1):
    #xs = []
    ys = []
    num_classes = -1
    for idx in range(dataset.__len__()):
        x, y  = dataset.__getitem__(idx)
        #xs.append(x)
        if isinstance(y, (np.int, int)):
            y = torch.LongTensor([y])
        num_classes = max(num_classes, y)
        ys.append(y.reshape(1))

    #new_data = torch.stack(xs)
    new_targets = torch.nn.functional.one_hot(torch.cat(ys), num_classes = num_classes.item()+1).float()
    if average:
        new_targets -= torch.mean(new_targets, dim=1).unsqueeze(1)
        new_targets *= multiplier
    #new_data.requires_grad = False
    new_targets.requires_grad = False
    #print(new_data.size(), new_targets.size())
    print(new_targets.size())
    #ret_dataset = TensorDataset(new_data, new_targets)
    dataset.targets = new_targets
    #ret_dataset.saved_indices = dataset.saved_indices
    return dataset

def convert_binarize_labels(binarize_labels):
    new = {}
    for k,v in binarize_labels.items():
        new[int(k)] = int(v)
    return new

def change_loader(loader, data_cnt=None, batch_size=None, shuffle=False, x_noise=None, noise=None):
    xs = []
    ys = []
    for x, y in loader:
        if batch_size is None:
            batch_size = len(x)
        xs.append(x)
        ys.append(y)
    xs = torch.cat(xs)
    ys = torch.cat(ys)
    if noise is not None:
        with torch.no_grad():
            ys = ys.float()
            ys += noise*torch.randn(list(ys.size()))
    if x_noise is not None:
        with torch.no_grad():
            xs += x_noise*torch.randn(list(xs.size()))

    if data_cnt is not None:
        idxs = np.random.choice(np.arange(len(ys)), data_cnt, replace=False)
        xs = xs[idxs]
        ys = ys[idxs]

    xs.requires_grad=False
    ys.requires_grad=False
    dataset = TensorDataset(xs, ys)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def change_loader2(loader, data_cnt=None, batch_size=None, shuffle=False):
    xs = []
    ys = []
    indices = np.arange(len(loader.dataset))
    if data_cnt is not None:
        indices = np.random.choice(indices, data_cnt, replace=False)
    if batch_size is None:
        for x,y in loader:
            batch_size = len(x)
            break
    dataset = torch.utils.data.Subset(loader.dataset, indices)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

class model_loader():
    def __init__(self, loader, model, device):
        self.model = model
        self.loader = loader
        self.iterator = iter(self.loader)
        self.device = device

    def __iter__(self):
        return self

    def __next__(self):
        try:
            x, y= next(self.iterator)
            return x.to(self.device), self.model(x.to(self.device)).detach().unsqueeze(1).expand(y.size())
        except StopIteration:
            self.iterator = iter(self.loader)
            raise StopIteration


def model_base_loader(loader, model, data_cnt=None, batch_size=None, shuffle=False, x_noise=None, noise=None):
    xs = []
    ys = []
    for x, y in loader:
        if batch_size is None:
            batch_size = len(x)
        xs.append(x)
        out = model(x)
        if isinstance(out, (torch.LongTensor, torch.FloatTensor)):
            ys.append(model(x).detach())
        elif isinstance(out, (np.float64, np.float32)):
            ys.append(torch.FloatTensor([float(out)]).float())
        elif isinstance(out, np.int):
            ys.append(torch.LongTensor([int(out)]).long())
        else:
            print(y)
            assert 0
    xs = torch.cat(xs)
    ys = torch.cat(ys)
    if noise is not None:
        with torch.no_grad():
            ys = ys.float()
            ys += noise*torch.randn(list(ys.size()))
    if x_noise is not None:
        with torch.no_grad():
            xs += x_noise*torch.randn(list(xs.size()))

    if data_cnt is not None:
        idxs = np.random.choice(np.arange(len(ys)), data_cnt, replace=False)
        xs = xs[idxs]
        ys = ys[idxs]

    xs.requires_grad=False
    ys.requires_grad=False
    dataset = TensorDataset(xs, ys)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def split_loader(loader, split_cnt=2, shuffle=False, batch_size=None):
    xs = []
    ys = []
    for x, y in loader:
        if batch_size is None:
            batch_size = len(x)
        xs.append(x)
        ys.append(y)
    xs = torch.cat(xs)
    ys = torch.cat(ys)

    tot_size = len(ys)
    xs.requires_grad=False
    ys.requires_grad=False
    xss = torch.split(xs,tot_size//split_cnt)
    yss = torch.split(ys,tot_size//split_cnt)
    for ys in yss:
        print(ys.size())
    datasets = [TensorDataset(xs,ys) for xs, ys in zip(xss, yss)]
    return [DataLoader(dataset, batch_size=batch_size, shuffle=shuffle) for dataset in datasets]

def pixel_changer(loader, shuffle=False, n_pixel=3):
    xs = []
    ys = []
    batch_size = None
    for x, y in loader:
        if batch_size is None:
            batch_size = len(x)
        xs.append(x)
        ys.append(y)
    xs = torch.cat(xs)
    ys = torch.cat(ys).float().flatten().numpy()
    np.shuffle(ys)
    with torch.no_grad():
        ys = torch.from_numpy(ys)
        xs.flatten(1)[:,-n_pixel:] = ys.unsqueeze(1).expand([len(ys), n_pixel])

    xs.requires_grad=False
    ys.requires_grad=False
    dataset = TensorDataset(xs, ys)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

if __name__ == '__main__':
    train_loader = get_loader('MNIST', 10, 2, train=False, shuffle=True, flatten=True, random_dataset=True)
    for x,y in train_loader:
        print(x.size(),y)
        exit()
'''
if __name__ == '__main__':
    train_loader = get_loader('MNIST', -1, 256, train=False, shuffle=True, flatten=True)
    model = torch.nn.Linear(28*28,10).to('cuda')
    new_loader, idxs, idxs = extract_hard_data(model, train_loader, 0)
    print(idxs)
    print(new_loader.dataset.__len__())
    for x,y in new_loader:
        print(x,y)
        exit()
if __name__ == '__main__':
    A = Loader_Dispensor('MNIST', 100, 10, download=False)
    loader = A.get_loader(5)
    for x, y in loader:
        print(x,y)
    loader = A.get_loader(10)
    for x, y in loader:
        print(x,y)
