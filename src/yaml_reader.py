import torch
from data_processor import get_loader, Loader_Dispensor
from train_package import model as model_package
from functools import partial
from train_package import loss
import os
import argparse
import inspect
import yaml
import numpy as np
import copy
import mup
from datetime import datetime

def replace_args(part, new_kwargs):
    _,_, f = part.__reduce__()
    f, _, k, n = f
    part2 = copy.deepcopy(part)
    part2.__setstate__( (f, _, {**k, **new_kwargs}, n) )
    return part2

class Saver():
    def __init__(self, save_path, nws, ops, trs, tes, tls, num=0):
        self.dump_dict = {'network': nws, 'optimizer': ops, 'train_dataset': trs, 'test_dataset': tes, 'train_loop': tls}
        self.save_path = save_path
        self.num = num

    def set_num(self, num):
        # the worker number
        self.num = num

    def save(self, model, device, info=None, the_base=False, name=None, **kwargs):
        dump_dict = {**self.dump_dict, **{'model': model.to('cpu').state_dict()}, **{'info': info}, **kwargs}
        if the_base:
            print(list(model.state_dict()))
            outfilename = self.save_path + '/base.data'
        else:
            assert info is not None
            cur_epoch = info['epochs']
            run_idx = info['run_idx']
            if name is None:
                outfilename = self.save_path + f"/data/{self.num}_{cur_epoch}_{run_idx}.data"
            else:
                outfilename = self.save_path + f"/data/{name}.data"
        torch.save(dump_dict, outfilename)
        model.to(device)

    def load(self, filename, path=None):
        if path is not None:
            return torch.load(f"{path}/{filename}")
        return torch.load(f"{self.save_path}/{filename}")

    def load_info(self, filename):
        return torch.load(filename)['info']

    def load_state_dict(self, filename):
        return torch.load(filename)['model']

def my_construct_mapping(self, node, deep=False):
    data = self.construct_mapping_org(node, deep)
    return {(str(key) if isinstance(key, int) else key): data[key] for key in data}

class YamlReader():
    def __init__(self, output_path, yaml_path=None, save_path=None):
        self.yaml_path = yaml_path if yaml_path is not None else f'{output_path}/my.yaml'
        self.output_path = output_path
        print(yaml_path)
        yaml.Loader.construct_mapping_org = yaml.Loader.construct_mapping
        yaml.Loader.construct_mapping = my_construct_mapping
        with open(self.yaml_path, 'r') as stream:
            self.d = yaml.load(stream, Loader=yaml.Loader)
        signature = inspect.signature(get_loader)
        self.trs = {**{k:v.default for k,v in signature.parameters.items()}, **self.d['train_dataset']}
        self.tes = {**{k:v.default for k,v in signature.parameters.items()}, **self.d['test_dataset']}
        self.fis = None

        model_name = list(self.d['network'])[0]
        self.model_class = partial(getattr(model_package, model_name), **self.d['network'][model_name])
        signature = inspect.signature(getattr(model_package, model_name))
        nwa = {**{k:v.default for k,v in signature.parameters.items()}, **self.d['network'][model_name]}
        pop_list = []
        for k,v in nwa.items():
            if v == inspect._empty:
                pop_list.append(k)
        for k in pop_list:
            nwa.pop(k)
        self.nws = {model_name: nwa}

        optimizer_name = list(self.d['optimizer'])[0]
        opt_attr = getattr(torch.optim, optimizer_name, None)
        if opt_attr is None:
            opt_attr = getattr(mup, optimizer_name)

        self.optim = partial(opt_attr, **self.d['optimizer'][optimizer_name])
        self.ops = {optimizer_name: self.d['optimizer'][optimizer_name]}

        self.tl_kwargs, self.tls = self.parse_train_loop(self.d['train_loop'])
        '''
        if self.tl_kwargs.get('scheduler'):
            scheduler_name = list(self.tl_kwargs['scheduler'])[0]
            self.tl_kwargs['scheduler'] = partial(getattr(torch.optim.lr_scheduler, scheduler_name),
                                                  **self.tl_kwargs['scheduler'][scheduler_name])
        '''
        save_path = self.output_path if save_path is None else save_path
        self.saver = Saver(save_path, self.nws, self.ops, self.trs, self.tes, self.tls)

    def update_model_param(self, dictionary):
        model_name = list(self.d['network'])[0]
        self.nws[model_name] = {**self.nws[model_name], **dictionary}
        self.model_class = partial(getattr(model_package, model_name), **self.nws[model_name])

    def update_opt_param(self, dictionary):
        optimizer_name = list(self.d['optimizer'])[0]
        self.ops[optimizer_name] = {**self.ops[optimizer_name], **dictionary}
        self.optim = partial(getattr(torch.optim, optimizer_name), **self.ops[optimizer_name])

    def get_model_param(self, name):
        model_name = list(self.d['network'])[0]
        return self.nws[model_name][name]

    def get_opt_param(self, name):
        optimizer_name = list(self.d['optimizer'])[0]
        return self.ops[optimizer_name][name]

    def parse_train_loop(self, tl_d):
        crit_name = list(tl_d['criterion'])[0]
        try:
            crit_func = getattr(torch.nn.modules.loss, crit_name)(**tl_d['criterion'][crit_name])
        except:
            crit_func = getattr(loss, crit_name)(**tl_d['criterion'][crit_name])

        m_name = list(tl_d['m'])[0]
        if m_name == 'Identity':
            m_func = getattr(torch.nn.modules.linear, m_name)()
        elif m_name == 'squeeze':
            m_func = partial(getattr(torch, m_name))
        else:
            m_func = getattr(torch.nn.modules.activation, m_name)(**tl_d['m'][m_name])

        tl_kwargs = {'criterion': crit_func, 'm': m_func, 'scheduler': tl_d.get('scheduler')}
        if tl_d.get('epochs') is not None:
            tl_kwargs['epochs'] = tl_d['epochs']

        if tl_kwargs.get('scheduler'):
            scheduler_name = list(tl_kwargs['scheduler'])[0]
            tl_kwargs['scheduler'] = partial(getattr(torch.optim.lr_scheduler, scheduler_name),
                                             **tl_kwargs['scheduler'][scheduler_name])

        return tl_kwargs, tl_d

    def get_loop_kwargs(self, update_args={}):
        return {**self.tl_kwargs, **update_args}

    def get_loaders(self, train_args = {}, test_args = {}):
        train_args  = {**self.d['train_dataset'], **train_args}
        test_args  = {**self.d['test_dataset'], **test_args}
        self.train_loader = get_loader(**train_args)
        self.trs['load_idxs'] = [int(x) for x in self.train_loader.dataset.saved_indices]
        self.test_loader = get_loader(**test_args)
        self.tes['load_idxs'] = [int(x) for x in self.test_loader.dataset.saved_indices]
        return self.train_loader, self.test_loader

    def get_loader_dispensor(self):
        train_dispensor = Loader_Dispensor(**self.d['train_dataset'])
        return train_dispensor

    def get_fim_loader(self, data_cnt=1000, train=True, batch_size=1):
        if self.d.get('fim_dataset') is not None:
            return get_loader(**self.d['fim_dataset'])

        # get loader must be called beforehand if not loading from known object
        assert self.trs is not None or self.tes is not None

        self.fis = {'train': train, 'data_cnt': data_cnt, 'batch_size': batch_size, 'shuffle': False}
        if train:
            self.fis['load_idxs'] = [int(x) for x in np.random.choice(self.trs['load_idxs'], data_cnt, replace=False)]
            self.fis = {**self.d['train_dataset'], **self.fis}
        else:
            self.fis['load_idxs'] = [int(x) for x in np.random.choice(self.tes['load_idxs'], data_cnt, replace=False)]
            self.fis = {**self.d['test_dataset'], **self.fis}
        return get_loader(**self.fis)

    def dump(self, dump_path=None):
        dump_dict = {'network': self.nws,
                     'optimizer': self.ops,
                     'train_dataset': self.trs,
                     'test_dataset': self.tes,
                     'train_loop': self.tls}

        if self.fis is not None:
            dump_dict['fim_dataset'] = self.fis

        dump_path = self.output_path if dump_path is None else dump_path
        with open(dump_path + f"/my.yaml", 'w') as f:
            yaml.dump(dump_dict, f, default_flow_style=False)

    def get_model(self, device=torch.device('cpu'), update_args = {}):
        if len(update_args) > 0:
            model_class = replace_args(self.model_class, update_args)
        else:
            model_class = self.model_class
        model_name = list(self.d['network'])[0]
        if 'mup' not in model_name:
            model = model_class().to(device)
        else:
            model_class1 = replace_args(self.model_class, {'width':1})
            model_class2 = replace_args(self.model_class, {'width':2})
            model = model_class()
            model1 = model_class1()
            model2 = model_class2()
            mup.set_base_shapes(model, model1, delta=model2)
            del model1
            del model2
            model = model.to(device)
        return model

    def get_opt(self, model, update_args={}, give_param_dict=False):
        if len(update_args) > 0:
            optim_class = replace_args(self.optim, update_args)
        else:
            optim_class = self.optim
        if give_param_dict:
            opt = optim_class(model)
        else:
            opt = optim_class(model.parameters())
        '''
        if self.tl_kwargs.get('scheduler') and isinstance():
            scheduler_name = list(self.tl_kwargs['scheduler'])[0]
            self.tl_kwargs['scheduler'] = getattr(torch.optim.lr_scheduler, scheduler_name)(opt, **self.tl_kwargs['scheduler'][scheduler_name])
        '''
        return opt

    def get_saver(self, num):
        self.saver.set_num(num)
        return self.saver

    def load_state_dict(self, filename, path=None):
        d = self.saver.load(filename, path)
        return d['model']

    def load_info(self, filename='base.data'):
        d = self.saver.load(filename)
        self.nws = d['network']
        self.ops = d['optimizer']
        self.trs = d['train_dataset']
        self.tes = d['test_dataset']
        self.tls = d['train_loop']
        model_name = list(self.d['network'])[0]
        self.model_class = partial(getattr(model_package, model_name), **self.nws[model_name])
        optimizer_name = list(self.d['optimizer'])[0]
        self.optim = partial(getattr(torch.optim, optimizer_name), **self.ops[optimizer_name])

        return d['info']

    def get_toprob(self):
        name = list(self.d['train_loop']['m'])[0]
        print(name)
        if 'Softmax' in name:
            return 'Softmax'
        else:
            return 'Gaussian'