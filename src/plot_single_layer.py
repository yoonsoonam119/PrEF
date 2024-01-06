import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import argparse
import os
import copy
from functools import partial
from collections import OrderedDict
import yaml
import string
from src.test_module_replace import get_pref

matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rc('font', **{'size':11})

def exp_format(cka):
    s = f"{1-cka: .1e}"
    return s[:-2] + s[-1]

def latex_transform(title, i = 0, alp=True):
    alphabet = list(string.ascii_lowercase)
    title = ['$\mathrm{' + s + '}$' for s in title.split()]
    if alp:
        title = " ".join(['$\mathrm{(' +alphabet[i] +')}$'] + title)
    else:
        roman = ['i', 'ii', 'iii', 'iv', 'v', 'vi']
        title = " ".join(['$\mathrm{(' + roman[i] + ')}$'] + title)
    print(title)
    return rf'{title}'

def cumul(arr):
    return np.array([np.sum(arr[:i]) for i in range(1,len(arr)+1)])
def cumul_std(arr):
    return np.array([np.sqrt(np.sum(np.power(arr[:i],2))) for i in range(1,len(arr)+1)])
def trunc(values, decs=3):
    return np.trunc(values*10**decs)/(10**decs)

def plot_subplot(ax, file_path_dict, projections, class_cnts, alp, xlabel, ylabel, title,
                 max_features, max_class_cnt, ticks, yticks, ylims, eig=False):
    for i, (name, projection) in enumerate(zip(file_path_dict.keys(), projections)):
        if not eig:
            ax.plot(np.arange(len(projection))+1, cumul(projection), color = f'C{i}')
        else:
            ax.plot(np.arange(len(projection)) + 1, projection/(projection[0]), color=f'C{i}')
    ax.set_title(latex_transform(title,0,alp=alp), y=-0.55)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height * 0.85])
    if ticks == 'log' or eig:
        ax.set_xscale('log')
        max_lim = int(np.log10(max_features)) + 1
        ax.set_xticks(np.logspace(0,max_lim, max_lim+1))
        ax.set_xlim(1, np.power(10, float(max_lim)))
    elif ticks == 'full':
        ax.set_xticks([0, max_features//2, max_features, 4*max_features//2 , 2*max_features])
        ax.set_xlim(0, max_features)
    elif ticks == 'zoom':
        ax.set_xticks([0, max_class_cnt//2, max_class_cnt, 3*max_class_cnt//2 , 2*max_class_cnt])
        ax.set_xlim(0, 2*max_class_cnt)
    elif isinstance(ticks, int):
        ax.set_xticks([0, ticks//4, ticks//2, 3*ticks//4 , ticks])
        ax.set_xlim(0, ticks)
    else:
        ax.set_xticks([max_class_cnt//2, max_class_cnt, max_class_cnt + max_class_cnt//2])
        ax.set_xlim(max_class_cnt//2, max_class_cnt + max_class_cnt//2)

    if eig:
        ax.set_yscale('log')
        ax.minorticks_off()
        ax.set_ylim(1e-5, 1e0)

    else:
        ax.set_yticks(yticks)
        ax.set_ylim(*ylims)

    for i, class_cnt in enumerate(class_cnts):
        ax.axvline(class_cnt, linestyle='dotted', color=f'C{i}')

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def plot_all(plot_path, module_name, name_path_dict, tps, sps, eigs, accs, ckas, class_cnts, alp=True,
             aylims=[0.0, 1.05], bylims=[0.0, 1.05], ayticks=[0.0, 0.25, 0.5, 0.75, 1.0], byticks=[0.0, 0.25, 0.5, 0.75, 1.0], ticks='full'):
    fig, axs = plt.subplots(1, 3, figsize=(10,2),gridspec_kw={'top':0.95, 'bottom': 0.15})
    plt.subplots_adjust(wspace=0.4)
    max_class_cnt = max(class_cnts)
    max_features = max([len(tp) for tp in tps])

    #target projections
    plot_subplot(axs[0], name_path_dict, tps, class_cnts, alp, '$k$', r'$\Pi^*(k)$', 'Target Projection',
                     max_features, max_class_cnt, ticks, ayticks, aylims, False)

    #self projections
    plot_subplot(axs[1], name_path_dict, sps, class_cnts, alp, '$k$', r'$\hat{\Pi}(k)$', 'Self Projection',
                 max_features, max_class_cnt, ticks, byticks, bylims, False)

    #eig
    plot_subplot(axs[2], name_path_dict, eigs, class_cnts, alp, '$k$', r'$\rho_k/\rho_1$', 'Eigenvalue',
                 max_features, max_class_cnt, ticks, ayticks, aylims, True)

    handles, labels = axs[0].get_legend_handles_labels()
    ps = [axs[2].plot([0], [0], color=f'C{i}', linestyle='solid')[0] for i, tit in enumerate(name_path_dict.keys())]
    legend1 = plt.legend(ps, [f'{title} ({str(acc*100)[:4]}%), [{exp_format(cka)}]' for title, acc, cka in zip(name_path_dict.keys() , accs, ckas)],
                         ncol=len(name_path_dict), loc='lower center', columnspacing=1, handlelength=1, bbox_to_anchor=(-2.0, 1.03, 2.0, 0.3))
    fig.add_artist(legend1)

    fig.savefig(os.path.join(plot_path, f'{module_name}_' + '_'.join(name_path_dict.keys())), dpi=300, bbox_inches='tight')
    plt.close(fig)

def read_dumps(name_path_dict, module_name):
    tps = []
    sps = []
    eigs = []
    accs = []
    ckas = []
    class_cnts = []
    for path in name_path_dict.values():
        tps.append(np.load(os.path.join(path, f'{module_name}_tp.npy')))
        sps.append(np.load(os.path.join(path, f'{module_name}_sp.npy')))
        eigs.append(np.load(os.path.join(path, f'{module_name}_eig.npy')))
        with open(os.path.join(path, 'info.yaml'), 'r') as stream:
            yaml_dict = yaml.load(stream, yaml.SafeLoader)
        accs.append(yaml_dict['acc'])
        ckas.append(yaml_dict['cka'][module_name])
        class_cnts.append(yaml_dict['num_classes'])

    return tps, sps, eigs, accs, ckas, class_cnts

def plot_from_model(model, train_loader, test_loader, module_names='fc', warmup=False):
    eigs, tps, sps, name, _, info = get_pref(model, train_loader, test_loader, module_names=module_names, load_features=False, warmup=warmup)

def plot_from_feature_dump(model, train_loader, test_loader, module_names='fc', warmup=False):
    eigs, tps, sps, name, _, info = get_pref(model, train_loader, test_loader, module_names=module_names, load_features=False, warmup=warmup)

def plot_from_alignment_dump(name_path_dict, module_name, plot_path=os.getcwd()):
    assert isinstance(name_path_dict, dict), 'dump_dirs must be path or list of paths'
    assert isinstance(module_name, str), 'only one module_name is supported - (must be a string)'

    name_path_dict = OrderedDict(name_path_dict)
    tps, sps, eigs, accs, ckas, class_cnts = read_dumps(name_path_dict, module_name)
    plot_all(plot_path, module_name, name_path_dict, tps, sps, eigs, accs, ckas, class_cnts)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--repeats", help="repeats", type=int, default=2)
    args = parser.parse_args()

    print(os.getcwd())
    name_path_dict = {'11':'../examples/data/temp', '22': '../examples/data/temp'}
    module_name = 'fc'
    plot_from_alignment_dump(name_path_dict, module_name, plot_path='../')