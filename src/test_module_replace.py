import os
import numpy as np
import torch
import torch.nn as nn
import torch.func as func
import yaml
from abc import ABC
from abc import abstractmethod
from src.utils import Info, get_y_form, y_transform, normalize, get_cka, init_batch_norm, load_from_npy, clear_files, mkdir

def fill_mult_arr(arr, to_add):
    if arr == []:
        for _ in range(len(to_add)):
            arr.append([])
    for i in range(len(to_add)):
        arr[i].append(to_add[i])

def mul_matching_size(mat,y):
    if len(mat.size()) == len(y.size()):
        return mat*y
    elif len(mat.size()) > len(y.size()):
        for _ in range(len(mat.size())-len(y.size())):
            y = y.unsqueeze(-1)
        return mat * y
    else:
        for _ in range(len(y.size())-len(mat.size())):
            y = y.squeeze(-1)
        return mat * y

def dump_tea(eig, true_projection, self_projections, name, dump_path, info=None, fs=''):
    np.save(f'{dump_path}/{name}_eig{fs}', eig)
    np.save(f'{dump_path}/{name}_tp{fs}', true_projection)
    np.save(f'{dump_path}/{name}_sp{fs}', self_projections)
    if info is not None:
        with open(f"{dump_path}/{name}_info{fs}.yaml", 'w') as f:
            yaml.dump(info, f, default_flow_style=False)

class PrEF_Wrapper(nn.Module):
    def __init__(self, arr, module):
        super(PrEF_Wrapper, self).__init__()
        self.PrEF_arr = arr
        self.module = module

    def forward(self, x):
        while len(self.PrEF_arr) != 0:
            self.PrEF_arr.pop(0)
        self.PrEF_arr.append(x.to('cpu').detach().flatten(1).numpy())
        return self.module(x)

def get_named_modules(model, extra_modules=[]):
    module_list = [nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d] + extra_modules
    module_list = tuple(module_list)
    ret_names = []
    for name, module in model.named_modules():
        if isinstance(module, module_list):
            ret_names.append(name)

    return ret_names


def replace2PrEF(module_dict, module, target_name, arr):
    if isinstance(module, PrEF_Wrapper):
        return

    for attr_str in dir(module):
        target_attr = getattr(module, attr_str)
        if target_attr == module_dict[target_name]:
            print('replaced: ', attr_str, target_name)
            arr.append('found')
            setattr(module, attr_str, PrEF_Wrapper(arr, target_attr))
            return
    # iterate through immediate child modules. Note, the recursion is done by our code no need to use named_modules()
    for name, immediate_child_module in module.named_children():
        if name == 'PrEF_arr':
            continue
        if immediate_child_module == module_dict[target_name]:
            arr.append('found')
            setattr(module, name, PrEF_Wrapper(arr, immediate_child_module))
            return
        replace2PrEF(module_dict, immediate_child_module, target_name, arr)

def replace2base(module):
    for attr_str in dir(module):
        target_attr = getattr(module, attr_str)
        #print(target_attr, isinstance(target_attr, PrEF_Wrapper))
        if isinstance(target_attr, PrEF_Wrapper):
            print('reverted: ', attr_str)
            setattr(module, attr_str, target_attr.module)
            return
    # iterate through immediate child modules. Note, the recursion is done by our code no need to use named_modules()
    for name, immediate_child_module in module.named_children():
        if name == 'PrEF_arr':
            continue
        if isinstance(immediate_child_module, PrEF_Wrapper):
            print('reverted: ', name)
            setattr(module, name, immediate_child_module.module)
            return
        replace2base(immediate_child_module)

def memory_check(a, memory):
    if memory is None or len(a)==0:
        return False
    elif np.sum(np.array([p.size for p in a]))*4 > memory:
        return True

class Features(ABC):
    def __init__(self, model, module_name, train_loader, y_type, num_classes, dump_name=None, device=None):
        self.pref_arr = []
        self.phi = None
        self.y = None
        self.y_type = y_type
        self.num_classes = num_classes
        self.model = model
        self.module_name = module_name
        self.dump_name = dump_name if dump_name is not None else module_name
        #self.device = device if device is not None else next(model.parameters()).device
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.file = None
        self.outs = None
        self.train_file = None
        self.test_file = None
        self.train_loader = train_loader

    def get_phi(self, loader, y_type, num_classes, memory_checker=None):
        outs = []
        phi = []
        ys = []
        for x, y in loader:
            with torch.no_grad():
                outs.append(self.model(x.to(self.device)).to('cpu').detach().numpy())
                ys.append(y_transform(y, y_type, num_classes))
                phi.append(self.get_feature(x, y))
            #print(outs[0].shape, ys[0].shape, phi[0].shape)
            #exit()
        self.phi = np.concatenate(phi, axis=0).astype('float32')
        self.ys = np.concatenate(ys, axis=0).astype('float32')
        self.outs = np.concatenate(outs, axis=0).astype('float32')
        return self.phi, self.ys, self.outs
        '''
        for x, y in self.train_loader:
            cur_feature = self.get_feature(x)
            if self.by_class:
                self.get_phi_by_class(cur_feature, memory_checker)
            else:
                if memory_checker is not None and memory_checker(self.phi):
                    break
                if self.phi is None:
                    self.phi = cur_feature[:]
                else:
                    self.phi = np.concatenate([self.phi,cur_feature])

                if self.y is None:
                    self.y = y_transform(y, self.y_type, self.num_classes)
                else:
                    self.y = np.concatenate([self.y,y_transform(y, self.y_type, self.num_classes)])
        '''
    def dump_phi(self, cur_feature, save_path, train=True):
        if train:
            if self.train_file is None:
                self.train_file = f"{save_path}/{self.dump_name}.npy"
                with open(self.train_file, 'wb') as f:
                    np.save(f, cur_feature)
            else:
                with open(self.train_file, 'ab') as f:
                    np.save(f, cur_feature)
        else:
            if self.test_file is None:
                self.test_file = f"{save_path}/{self.dump_name}_test.npy"
                with open(self.test_file, 'wb') as f:
                    np.save(f, cur_feature)
            else:
                with open(self.test_file, 'ab') as f:
                    np.save(f, cur_feature)

    def svd(self):
        if isinstance(self.phi, list):
            self.u = []
            self.v = []
            self.s = []
            for i in range(len(self.phi)):
                u, s, v = np.linalg.svd(self.phi, full_matrices=False)
                self.u.append(u)
                self.v.append(v)
                self.s.append(s)
                print(f'u{i}', u.shape)
                print(f's{i}', s.shape)
                print(f'v{i}', v.shape)

        else:
            self.u, self.s, self.v = np.linalg.svd(self.phi, full_matrices=False)
            print('u', self.u.shape)
            print('s', self.s.shape)
            print('v', self.v.shape)
        return self.u, self.s, self.v

    def fTf(self):
        # c X p
        mat = self.ys.T @ self.phi
        self.ratios = np.diag(mat @ (mat.T)) / len(self.ys)

    def load(self, save_path):
        if self.file is None:
            self.phi = load_from_npy(save_path, f"{self.dump_name}.npy")
        else:
            self.phi = load_from_npy("",self.file)

        self.y = load_from_npy(save_path, f"y.npy")

    def eig_function(self, x=None, v_cnt=None, smart_cut=True):
        if x is None:
            return self.u

        #print(self.s[:10])
        if smart_cut:
            s = self.s / self.s[0]
            for idx, s_ in enumerate(s):
                if s_ < 1e-8:
                    v_cnt = idx
                    break

        if v_cnt is None:
            v_cnt = list(self.v.shape)[1]

        self.model.eval()
        self.model = self.model.to(self.device)
        outs = self.model(x.to(self.device))
        cur_feature = self.get_feature(x)

        return cur_feature @ (self.v[:v_cnt].T), cur_feature, outs.to('cpu').detach().numpy()

    @abstractmethod
    def get_feature(self, x, y=None):
        return

    @abstractmethod
    def finish(self):
        self.model.to('cpu')
        replace2base(self.model)

    @abstractmethod
    def get_feature_batch(self, x):
        self.model(x.to(self.device))

    @abstractmethod
    def clean_up(self):
        self.model.to('cpu')
        replace2base(self.model)
        self.train_file = None
        self.test_file = None

class Forward_Features(Features):
    def __init__(self, model, module_name, train_loader, y_type, num_classes, dump_name=None, device=None):
        super(Forward_Features, self).__init__(model, module_name, train_loader, y_type, num_classes, dump_name, device)
        replace2PrEF(dict(model.named_modules()), model, module_name, self.pref_arr)
        assert self.pref_arr[0] == 'found', 'module name does not match any modules in the model'
        self.pref_arr.pop(0)
        self.model.to(self.device)
        self.by_class = False

    def get_feature(self, x, y=None):
        return self.pref_arr.pop(0)

    def finish(self):
        self.model.to('cpu')
        replace2base(self.model)

    def get_feature_batch(self, x):
        self.model(x.to(self.device))

    def clean_up(self):
        self.model.to('cpu')
        replace2base(self.model)

class Backward_Features(Features):
    def __init__(self, model, module_name, train_loader, y_type, num_classes, dump_name=None, device=None, feature_cnt=None, concatenate=False, by_class=False):
        super(Backward_Features, self).__init__(model, module_name, train_loader, y_type, num_classes, dump_name, device)
        self.feature_cnt = feature_cnt
        self.model.to(self.device)
        self.get_layer_names()
        self.concatenate = concatenate
        self.by_class= by_class
        if feature_cnt is not None:
            self.get_feature_cut()
        else:
            self.feature_cut_idxs = None

    def get_layer_names(self):
        module = dict(self.model.named_modules())[self.module_name]
        self.name_p_dict = {self.module_name + f'.{name}': p for name, p in module.named_parameters()}

    def get_feature_cut(self, max_cut=10000, sample_batch_cnt=10):
        norms = None
        for i, (x, y) in enumerate(self.train_loader):
            if i == sample_batch_cnt:
                break
            ret = func.jacrev(func.functional_call, 1)(self.model, self.name_p_dict, x.to(self.device))
            if self.concatenate:
                new_ret = {}
                muls = y.to(self.device)
                for k, v in ret.items():
                    new_ret[k] = torch.sum(mul_matching_size(v, muls), dim=1)
                ret = new_ret
            if self.by_class:
                ret = np.concatenate([p.flatten(2).to('cpu').detach().numpy().astype('float32') for name, p in ret.items()], axis=2)
                if ret.shape[2] > max_cut:
                    self.feature_cut_idxs = None
                    return
                if norms is None:
                    norms = [np.zeros(ret.shape[2]) for _ in range(ret.shape[1])]
                print(torch.cuda.memory_allocated(device=self.device))
                for i in range(len(norms)):
                    norms[i] += np.sum(np.power(ret[:,i,:], 2), axis=0)
            else:
                ret = np.concatenate([p.flatten(1).to('cpu').detach().numpy().astype('float32') for name, p in ret.items()], axis=1)
                if ret.shape[1] > max_cut:
                    self.feature_cut_idxs = None
                    return
                if norms is None:
                    norms = np.zeros(ret.shape[1])
                print(torch.cuda.memory_allocated(device=self.device))
                norms += np.sum(np.power(ret,2),axis=0)
        if self.by_class:
            self.feature_cut_idxs = [np.argpartition(norms[i], -max_cut)[-max_cut:] for i in range(len(norms))]
        else:
            self.feature_cut_idxs = np.argpartition(norms, -max_cut)[-max_cut:]

    def get_feature(self, x, y=None):
        while len(self.pref_arr) > 0:
            self.pref_arr.pop(0)
        ret = func.jacrev(func.functional_call, 1)(self.model, self.name_p_dict, x.to(self.device))
        if self.concatenate:
            assert y is not None, 'requires y for concatenate=True option'
            muls = y.to(self.device)
            new_ret = {}
            for k, v in ret.items():
                new_ret[k] = torch.sum(mul_matching_size(v,muls), dim=1)
                #print(v.size(), new_ret[k].size())
            ret = new_ret

        if self.by_class:
            ret = np.concatenate([p.flatten(2).to('cpu').detach().numpy().astype('float32') for name, p in ret.items()],
                                 axis=2)
            # n X c X p
            if self.feature_cut_idxs is not None:
                ret = [ret[:, i, self.feature_cut_idxs[i]] for i in range(self.feature_cut_idxs)]
            else:
                ret = [ret[:, i, :] for i in range(ret.shape[1])]
        else:
            ret = np.concatenate([p.flatten(1).to('cpu').detach().numpy().astype('float32') for name, p in ret.items()],
                                 axis=1)
            # n X (c X p)
            if self.feature_cut_idxs is not None:
                ret = ret[:, self.feature_cut_idxs]

        return ret

    def finish(self):
        self.model.to('cpu')

    def get_feature_batch(self, x):
        self.model(x.to(self.device))

    def clean_up(self):
        self.model.to('cpu')

    def get_phi_by_class(self, cur_feature, memory_checker=None):
        if self.phi is None:
            self.phi = [cur_feature[i][:] for i in cur_feature]
        else:
            for i in range(self.phi):
                self.phi[i] = np.concatenate([self.phi[i],cur_feature[i]])

feature_dict = {p.__name__: p for p in Features.__subclasses__()}

def tea(eig_funcs, dnn_outs, ys, num_classes, zero_mean=True, qr=True):
    if isinstance(eig_funcs, list):
        eig_funcs = np.concatenate(eig_funcs, axis=0).astype('float32')
    if isinstance(dnn_outs, list):
        dnn_outs = np.concatenate(dnn_outs, axis=0).astype('float32')
    if isinstance(ys, list):
        ys = np.concatenate(ys, axis=0).astype('float32')
    print(eig_funcs.shape, dnn_outs.shape, ys.shape)
    test_cnt = dnn_outs.shape[0]
    label_cnt = dnn_outs.shape[1]
    base_norm = np.sqrt(test_cnt * label_cnt)
    if zero_mean:
        y_mean = np.mean(ys, axis=0).astype('float32')
        ys -= y_mean
    normalize(ys)
    dnn_norm = normalize(dnn_outs)
    if qr:
        eig_funcs, r = np.linalg.qr(eig_funcs)
    else:
        normalize(eig_funcs)
    #print(eig_funcs.shape)
    #print(dnn_outs.shape)
    #print(ys.shape)
    #exit()
    #print(eig_funcs[:, 0])

    true_inners = np.sum(np.power(ys.T @ eig_funcs, 2), axis=0)/num_classes
    dnn_inners = np.sum(np.power(dnn_outs.T @ eig_funcs, 2), axis=0)/num_classes
    print(true_inners.shape)
    print(dnn_inners.shape)

    return true_inners, dnn_inners, dnn_norm

def get_pref(model, train_loader, test_loader, module_name, dump_path=None, device=None,
              direction='Forward_Features', memory=None, extra_modules=[], warmup=False):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to('cpu')
    module_names = get_named_modules(model, extra_modules)
    if isinstance(module_name, str):
        module_name = {module_name: module_name}
    elif isinstance(module_name, list):
        assert len(module_name) == 1, "Only one module supported for this function"
        module_name = {module_name[0]: module_name[0]}
    elif isinstance(module_name, dict):
        assert len(module_name) == 1, "Only one module supported for this function"
    else:
        assert 0, f"module name must be string or length 1 array or dict"

    name = list(module_name)[0]
    dump_name = module_name[name]
    assert name in module_names, f'Module name {name} not found. This is the list of module names:\n {module_names}'
    print(f'dumping following module: {module_name}')

    y_type, num_classes = get_y_form(model, train_loader)

    if warmup:
        init_batch_norm(model, train_loader)

    feature_module = feature_dict[direction](model, name, train_loader, y_type, num_classes, dump_name)
    info = Info(feature_module, num_classes)
    _, train_ys, train_outs = feature_module.get_phi(train_loader, y_type, num_classes)
    info.add(train_outs, train_ys, train=True)
    eig_funcs = []
    dnn_outs = []
    ys = []
    _, sqrt_eigs, _ = feature_module.svd()
    features = []
    for x,y in test_loader:
        eig_func, cur_feature, dnn_out = feature_module.eig_function(x)
        eig_funcs.append(eig_func)
        features.append(cur_feature)
        dnn_outs.append(dnn_out)
        y = y_transform(y, y_type, num_classes)
        ys.append(y)
        info.add(dnn_out, y, train=False)
    feature_module.clean_up()
    tps, sps, sp_norm = tea(eig_funcs, dnn_outs, ys, num_classes)
    info.norm = sp_norm
    info.get_cka(name, features, dnn_outs)
    if dump_path is not None:
        print(f'dumping at {dump_path}')
        dump_tea(np.power(sqrt_eigs,2), tps, sps, name, dump_path, info.get())
    return np.power(sqrt_eigs,2), tps, sps, name, dump_path, info.get()

def dump_pref_from_feature_dump(dump_path, module_names=None, v_cnt=None, smart_cut=True, warmup=True):
    if isinstance(module_names, str):
        module_names = [module_names]
    elif module_names is None:
        files = [file for file in os.listdir(dump_path)]
        module_names = []
        for filename in files:
            if filename.endswith('_test.npy') and filename != 'y_test.npy':
                module_names.append(filename[:-9])

    check_list = module_names + ['y']
    for module_name in check_list:
        file = os.path.join(dump_path,f'{module_name}.npy')
        file_test = os.path.join(dump_path,f'{module_name}_test.npy')
        assert os.path.isfile(file), f'file {file} not found'
        assert os.path.isfile(file_test), f'file {file_test} not found'

    print(f'dumping following modules {module_names}')
    train_y = load_from_npy(dump_path, "y.npy")
    test_y = load_from_npy(dump_path, "y_test.npy")
    train_outs = load_from_npy(dump_path, "dnn_train_out.npy")
    test_outs = load_from_npy(dump_path, "dnn_test_out.npy")

    info = Info(module_names, train_y.shape[1])
    info.add(train_outs, train_y, train=True)
    info.add(test_outs, test_y, train=False)
    for module_name in module_names:
        phi_train = load_from_npy(dump_path, f"{module_name}.npy")
        phi_test = load_from_npy(dump_path, f"{module_name}_test.npy")
        u,s,v = np.linalg.svd(phi_train, full_matrices=False)

        if v_cnt is None:
            v_cnt = list(v.shape)[1]
            if smart_cut:
                for idx, s_ in enumerate(s/s[0]):
                    if s_ < 1e-8:
                        v_cnt = idx
                        break

        eig_funcs = phi_test @ (v[:v_cnt].T)
        print(eig_funcs.shape, test_outs.shape[1], test_y.shape)
        tps, sps, sp_norm = tea(eig_funcs, test_outs, test_y, test_y.shape[1])
        info.norm = sp_norm
        info.get_cka(module_name, phi_test, test_outs)
        dump_tea(np.power(s,2), tps, sps, module_name, dump_path)

    with open(f"{dump_path}/info.yaml", 'w') as f:
        yaml.dump(info.get(), f, default_flow_style=False)

def dump_ours(model, train_loader, test_loader, dump_path=os.getcwd(), device=None, module_names=None, direction='Forward_Features', memory=None, extra_modules=[], load_features=False, warmup=False):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to('cpu')
    if module_names is None:
        module_names = get_named_modules(model, extra_modules)
        print('please specify module to dump features. This is the list of module names:')
        assert 0, module_names
    elif isinstance(module_names, str):
        module_names = {module_names: module_names}
    elif isinstance(module_names, list):
        module_names = {v:v for v in module_names}
    assert isinstance(module_names, dict), 'module_names must be converted to dict'
    print(f'dumping followin modules {module_names}')

    y_type, num_classes = get_y_form(model, train_loader)

    if warmup:
        init_batch_norm(model, train_loader)

    names = []
    dump_names = []
    cnts = []
    for name, dump_name in module_names.items():
        feature_module = feature_dict[direction](model, name, train_loader, y_type, num_classes, dump_name)
        if load_features:
            feature_module.load(dump_path)
        else:
            feature_module.get_phi()
        activations = feature_module.phi > 1e-5
        dump_names.append(dump_name)
        names.append(name)
        cnts.append(len(set([tuple(x) for x in activations])))
        #cnts.append(np.sum(np.sum(activations, axis=0) > 0))
        print(name, dump_name, cnts[-1], activations.shape[1])

    return names, dump_names, cnts

def dump_feature_matrix(model, train_loader, test_loader, module_names=None, dump_path=os.getcwd(), device=None, direction='Forward_Features', memory=None, extra_modules=[], warmup=True):
    mkdir(dump_path)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to('cpu')
    all_module_names = get_named_modules(model, extra_modules)
    if module_names is None:
        print('please specify module to dump features. This is the list of module names:')
        assert 0, all_module_names
    elif isinstance(module_names, str):
        module_names = {module_names: module_names}
    elif isinstance(module_names, list):
        module_names = {v:v for v in module_names}
    assert isinstance(module_names, dict), 'module_names must be converted to dict'

    for module_name in module_names.keys():
        assert module_name in all_module_names, f'{module_name} not found. This is the list of module names:\n {all_module_names}'

    y_type, num_classes = get_y_form(model, train_loader)

    if warmup:
        init_batch_norm(model, train_loader)
    print(module_names)

    module_list = [feature_dict[direction](model, name, train_loader, y_type, num_classes, dump_name) for name, dump_name in module_names.items()]

    clear_files(dump_path, list(module_names.items()) + ['y', 'y_test', 'dnn_train_out', 'dnn_test_out'])
    train_y_file = os.path.join(dump_path,'y.npy')
    train_out_file = os.path.join(dump_path,'dnn_train_out.npy')
    test_y_file = os.path.join(dump_path,'y_test.npy')
    test_out_file = os.path.join(dump_path,'dnn_test_out.npy')

    for x, y in train_loader:
        with torch.no_grad():
            outs = model(x.to(device)).to('cpu').detach().numpy()
        with open(train_out_file, 'ab') as f:
            np.save(f, outs)
        with open(train_y_file, 'ab') as f:
            np.save(f, y_transform(y, y_type, num_classes))
        for idx, module in enumerate(module_list):
            module.dump_phi(module.get_feature(x, y), dump_path)

    for x, y in test_loader:
        with torch.no_grad():
            outs = model(x.to(device)).to('cpu').detach().numpy()
        with open(test_out_file, 'ab') as f:
            np.save(f, outs)
        with open(test_y_file, 'ab') as f:
            np.save(f, y_transform(y, y_type, num_classes))
        for idx, module in enumerate(module_list):
            module.dump_phi(module.get_feature(x, y), dump_path, train=False)

    for module in module_list:
        module.clean_up()

class Forward_Kernel():
    def __init__(self, model, train_loader, dump_path=os.getcwd(), device=None, module_names=None, memory=None, extra_modules=[],
                 load_features=False, warmup=False):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        model.to('cpu')
        if module_names is None:
            module_names = get_named_modules(model, extra_modules)[:-1]
            module_names = {module_names[0]:'last'}
            print(module_names)
        elif isinstance(module_names, list):
            module_names = {v:v for v in module_names}
        assert len(module_names)== 1, 'need to do only one layer at a time! (or module name may not be specified)'

        y_type, num_classes = get_y_form(model, train_loader)

        if warmup:
            init_batch_norm(model, train_loader)
        model.eval()
        print(module_names)
        self.module_list = [Forward_Features(model, name, train_loader, y_type, num_classes, dump_name, device=device) for name, dump_name in module_names.items()]

        assert len(self.module_list)== 1, 'need to do only one layer at a time!'

        for feature_module in self.module_list:
            if load_features:
                feature_module.load(dump_path)
            else:
                feature_module.get_phi()

            u,s,v = np.linalg.svd(feature_module.phi, full_matrices=False)
            ys = feature_module.y
            print('u,s,v', u.shape, s.shape, v.shape)
            #self.func_vec = v.T@((u.T@ys)/np.expand_dims(s,1))/np.sqrt(len(ys))
            self.func_vec = v.T@((u.T@ys)/np.expand_dims(s,1))
            #self.func_vec = v.T@((u.T@ys)/np.expand_dims(s,1))/len(ys)
            weights = (u.T@ys)/np.sqrt(len(ys))
            self.weight_ratios = np.sum(np.power(weights,2),axis=1)
            self.weight_ratios /= np.sum(self.weight_ratios)
            #print(self.weight_ratios.shape)
            #print(self.func_vec.shape)
            break
        '''
        for x, y in train_loader:
            for module in self.module_list:
                cur_feature = module.get_feature(x)
                module.dump_phi(cur_feature, y, module.outs, dump_path)
            full_phi.append(cur_feature)

            y = y_transform(y,np.zeros_like(module.outs))
            ys.append(y)
        '''


    def function(self, x, astensor=False):
        for module in self.module_list:
            cur_feature = module.get_feature(x)
            ret = cur_feature @ self.func_vec
        #print(ret.shape)
        if astensor:
            ret = torch.from_numpy(ret).float().to(x.device)
        return ret

    def __call__(self,x):
        return self.function(x, astensor=True)

    def eval(self):
        return

    def train(self):
        return

    def parameters(self):
        return iter([torch.randn(1).to(self.device)])

class NTK():
    def __init__(self, model, train_loader, dump_path=os.getcwd(), device=None, module_names=None, memory=None, extra_modules=[], warmup=False):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        model.to('cpu')
        if module_names is None:
            module_names = get_named_modules(model, extra_modules)
        if isinstance(module_names, list):
            module_names = {v:v for v in module_names}
        assert len(module_names)== 1, 'need to do only one layer at a time! (or module name may not be specified)'

        if warmup:
            init_batch_norm(model, train_loader)
        model.eval()
        print(module_names)
        self.module_list = [Backward_Features(model, name, train_loader, dump_name, by_class=True, device=device) for name, dump_name in module_names.items()]
        full_phi = [] # array of phis (per class)
        ys = [] # array of array of ys
        for x, y in train_loader:
            #module_list[0].get_feature_batch(x)
            cur_loops = []
            for module in self.module_list:
                cur_feature = module.get_feature(x)
                fill_mult_arr(cur_loops, cur_feature)
            for i in range(len(cur_loops)):
                cur_loops[i] = np.concatenate(cur_loops[i],axis=1)
            print('curloops', len(cur_loops), cur_loops[0].shape)
            fill_mult_arr(full_phi, cur_loops)

            y = y_transform(y,np.zeros([y.size()[0],len(cur_loops)]))
            sliced_y = [y[:,i] for i in range(y.shape[1])]
            fill_mult_arr(ys, sliced_y)

        for i in range(len(ys)):
            ys[i] = np.concatenate(ys[i],axis=0)
        print('ys', len(ys), ys[0].shape)

        self.func_vecs = []
        for i in range(len(full_phi)):
            phi = np.concatenate(full_phi[i],axis=0)
            print('full phis', phi.shape)
            u,s,v = np.linalg.svd(phi, full_matrices=False)
            if i == 0:
                print('u,s,v', u.shape, s.shape, v.shape)
            self.func_vecs.append( v.T@((u.T@ys[i])/s)/np.sqrt(len(ys[i])))

    def function(self, x, astensor=False):
        cur_loops = []
        outs = []
        for module in self.module_list:
            cur_feature = module.get_feature(x)
            fill_mult_arr(cur_loops, cur_feature)
        for i in range(len(cur_loops)):
            cur_loops[i] = np.concatenate(cur_loops[i], axis=1)
            outs.append(cur_loops[i] @ self.func_vecs[i])
        ret = np.stack(outs).T
        if astensor:
            ret = torch.from_numpy(ret).float().to(x.device)
        return ret

    def __call__(self,x):
        return self.function(x, astensor=True)

    def eval(self):
        return

    def train(self):
        return

    def parameters(self):
        return iter([torch.randn(1).to(self.device)])

if __name__ == '__main__':
    from train_package.model import fc
    from train_package.model import ResNet18
    from data_processor import get_loader

    train_loader = get_loader('Little_MNIST', 200,10,flatten=True)
    test_loader = get_loader('Little_MNIST', 200,10,flatten=True, train=False)
    model = fc(169,10,2,num_classes=10).to('cuda')
    #dump_feature_matrix(model, train_loader, module_names = ['seq.1.p'], direction='Backward_Features', dump_path=os.getcwd()+'/data')
    #dump_pref(model, train_loader, test_loader,module_names = ['seq.1.p'], dump_path=os.getcwd() +'/data', direction='Backward_Features', load_features=True, warmup=False)
    dump_pref(model, train_loader, test_loader,module_names = ['seq.1.p'], dump_path=os.getcwd() +'/data', direction='Backward_Features', load_features=False, warmup=False)
