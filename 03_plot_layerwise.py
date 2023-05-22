import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import torch
import argparse
import os
from collections import OrderedDict
import yaml
import string

matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rc('font', **{'size':11})
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

linest = ['solid', 'solid', 'dotted']
alphas = [1, 1, 1]


def latex_transform(title, i = 0):
    alphabet = list(string.ascii_lowercase)
    title = ['$\mathrm{' + s + '}$' for s in title.split()]
    title = " ".join(['$\mathrm{(' +alphabet[i] +')}$'] + title)
    return rf'{title}'

def cumul(arr):
    return np.array([np.sum(arr[:i]) for i in range(1,len(arr)+1)])
def cumul_std(arr):
    return np.array([np.sqrt(np.sum(np.power(arr[:i],2))) for i in range(1,len(arr)+1)])
def trunc(values, decs=3):
    return np.trunc(values*10**decs)/(10**decs)

class PlotInfo():
    def __init__(self, name, label, color=None):
        self.name = name
        self.kwargs = {'label':label}
        if color is not None:
            self.kwargs['color'] = color

    def plot(self, ax, y, plot_max=False, cumulative=True, fix_x=None, xlim=None, linestyle='solid', alpha=1):
        #if plot_max:
        #    ax.axhline(np.sum(y), linestyle=linestyle, color=self.kwargs.get('color'), alpha=0.8, linewidth=0.9)
        if fix_x is not None:
            print(fix_x-y.shape[-1])
            y=np.pad(y, (0,fix_x-y.shape[-1]), constant_values=(0,0 if cumulative else min(y)))
        if len(list(y.shape)) > 1:
            if cumulative:
                y_out = cumul(y[0])
                y_std = cumul_std(y[1])
            else:
                y_out = y[0]
                y_std = y[1]
            markers, caps, bars = ax.errorbar(np.arange(len(y_out)) + 1, y_out, y_std, ecolor=self.kwargs.get('color'))
            [bar.set_alpha(0.5) for bar in bars]
        else:
            if cumulative:
                y_out = cumul(y)
            else:
                y_out = y
            if xlim is not None:
                y_out = y_out[:xlim]
            print(self.kwargs['label'])
            ax.plot(np.arange(len(y_out))+1,y_out,linestyle=linestyle,alpha=alpha,**self.kwargs)

        return np.arange(len(y_out)) + 1

name2symbol = {}
for start in ['init', '5', '30', '100', 'trained']:
    name2symbol[f'{start}_last'] = [f"penultimate", f"C4"]
    name2symbol[f'{start}_last_dnn'] = [f"penultimate", f"C4"]
    for i in range(30):
        if i < 4:
            name2symbol[f'{start}_l{i}'] = [f"{i}", f"C{i}"]
            name2symbol[f'{start}_l{i}_dnn'] = [f"{i}", f"C{i}"]
        else:
            name2symbol[f'{start}_l{i}'] = [f"{i}", f"C{i+1}"]
            name2symbol[f'{start}_l{i}_dnn'] = [f"{i}", f"C{i+1}"]

for lr in ['1e-01', '1e-02', '1e-03', '1e-04', '1e-05', '1e-06']:
    name2symbol[lr] = [lr, None]
    name2symbol[lr +'_eig'] = [lr, None]
    name2symbol[lr + '_S_S'] = [lr, None]
    name2symbol[lr + '_S_R'] = [lr, None]
    name2symbol[lr + '_dnn'] = [lr, None]
name2plt = {}
for name, arr in name2symbol.items():
    name2plt[name] = PlotInfo(name, *arr)

def plot_all(tps, sps, eigs, filenames, class_cnt=None, max_lim=None, log=False):
    fig, axs = plt.subplots(1, 3, figsize=(10,2),gridspec_kw={'top':0.95, 'bottom': 0.15})
    plt.subplots_adjust(wspace=0.4)

    ax =axs[0]
    for i, tp in enumerate(tps):
        for name, v in tp.items():
            x = name2plt[name].plot(ax, v, plot_max=max_lim is not None, xlim=max_lim, linestyle=linest[i], alpha=alphas[i])
    ax.set_title(latex_transform('Target Projection',0), y=-0.5)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height * 0.85])
    ax.set_xticks(list(np.arange(0, max_lim, max_lim // 4)) + [max_lim])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylim(0, 1.05)
    if log:
        ax.set_xscale('log')
        ax.set_xticks([1, 10, 100, 1000, 10000])
        ax.set_xlim(1, max_lim)
    # ax.minorticks_off()
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    ax.set_xlabel('k')
    ax.set_ylabel(r'$\mathrm{TEA}(f^*,k)$')

    #self projections
    ax =axs[1]
    for i, sp in enumerate(sps):
        for name, v in sp.items():
            x = name2plt[name].plot(ax, v, plot_max=max_lim is not None, xlim=max_lim, linestyle=linest[i], alpha=alphas[i])
    ax.set_title(latex_transform('Self Projection',1), y=-0.5)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height * 0.85])
    ax.set_xticks(list(np.arange(0, max_lim, max_lim // 4)) + [max_lim])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylim(0, 1.05)
    if log:
        ax.set_xscale('log')
        ax.set_xticks([1, 10, 100, 1000, 10000])
        ax.set_xlim(1, max_lim)
    # ax.set_yscale('log')
    # ax.minorticks_off()
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    ax.set_xlabel('k')
    ax.set_ylabel(r'$\mathrm{TEA}(\hat{f}$  $,k)$')

    #eig
    ax =axs[2]
    just_eig(ax, eigs, max_lim, class_cnt, log)

    handles, labels = axs[0].get_legend_handles_labels()
    size = len(handles)//len(titles)
    new_handles = [tuple([handles[i+k*size] for k in range(len(titles))]) for i in range(size)]
    new_handles = [tuple(ax.plot([],[], ' '))[0]] + new_handles
    labels = [labels[i] for i in range(size)]
    labels = ['layers:'] + labels
    leg=fig.legend(new_handles, labels, loc='lower right', ncol=len(names)+1, frameon=True,
                   columnspacing=1, handlelength=1, bbox_to_anchor=(0.05, 0.85, 0.55, 0.3))

    fig.savefig(f'plot/layerwise_compare_{filenames[0]}',dpi=300, bbox_inches='tight')
    plt.close(fig)

def just_eig(ax, eigs, max_lim, class_cnt, log, lim=False):
    for i, eig in enumerate(eigs):
        for name, v in eig.items():
            x = name2plt[name].plot(ax, v/v[0], cumulative=False, xlim=max_lim, linestyle=linest[i], alpha=alphas[i])
    ax.set_title(latex_transform('Eigenvalue',2), y=-0.5)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height*0.85])
    ax.set_xlabel('k')
    ax.set_xticks(list(np.arange(0, max_lim, max_lim // 4)) + [max_lim])
    ax.set_yscale('log')
    ax.minorticks_off()
    #ax.set_ylim(1e0,1e12)
    ax.set_ylim(1e-5,1e0)
    ax.set_ylabel(r'$\rho_k/\rho_1$')

    if log:
        ax.set_xscale('log')
        ax.set_xticks([1, 10,100,1000,10000])
        ax.set_xlim(1,max_lim)
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')

def cumul_eig(ax, eigs, max_lim, class_cnt, log):
    for i, eig in enumerate(eigs):
        for name, v in eig.items():
            v[0]=0
            x = name2plt[name].plot(ax, v/np.sum(v), cumulative=True, xlim=max_lim, linestyle='solid' if i ==1 else 'dashed')
    ax.set_title(latex_transform('Cumul Eigenvalue',2), y=-0.5)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height*0.85])
    ax.set_xlabel('k')
    ax.set_xticks(list(np.arange(0, max_lim, max_lim // 4)) + [max_lim])
    #ax.set_yscale('log')
    ax.minorticks_off()
    ax.set_ylim(0,1)
    if log:
        ax.set_xscale('log')
        ax.set_xticks([1,10,100,1000,10000])
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    ax.set_ylabel(r'$\Sigma_i^k \rho_i/ \Sigma_j^p \rho_j$')

def read_tps(titles, names, do_plot=True, xlim=None):
    dicts = []
    for title in titles:
        d = OrderedDict()
        for name in names:
            d[name] = np.load(f'{args.output}/data/{title}/{name}_tp.npy')
        dicts.append(d)

    return dicts

def read_sps(titles, names, do_plot=True, xlim=None):
    dicts = []
    for title in titles:
        d = OrderedDict()
        for name in names:
            d[name] = np.load(f'{args.output}/data/{title}/{name}.npy')
        dicts.append(d)

    return dicts

def read_eigs(titles, names, do_plot=True, xlim=None):
    dicts = []
    for title in titles:
        d = OrderedDict()
        for name in names:
            d[name] = np.load(f'{args.output}/data/{title}/{name}_eig.npy')
            if xlim is not None:
                d[name] = np.clip(d[name][:xlim]/(d[name][0]), a_min=1e-8, a_max=None)
        dicts.append(d)

    return dicts

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.getcwd())
    parser.add_argument("-y", "--yamlpath", help="yaml filename", type=str, required=True)
    parser.add_argument("-x", "--xlim", help="maximum x", type=int, default=1000)
    parser.add_argument("-t", "--tick", help="number of ticks in x axis", type=int, default=5)
    parser.add_argument("-c", "--class_cnt", help="number of classes", type=int, default=10)
    args = parser.parse_args()

    title = os.path.split(args.yamlpath)[1][:-5]
    titles = [title]
    f_list = os.listdir(os.path.join(args.output, 'data', title))
    f_list.sort()
    names = []
    sp_names = []
    for filename in f_list:
        if filename.startswith('trained_'):
            if filename.endswith('_dnn.npy'):
                sp_names.append(filename[:-4])
            elif filename.endswith('_tp.npy'):
                names.append(filename[:-7])
    log = True

    d_tps = read_tps(titles, names, do_plot=False)
    d_sps = read_sps(titles, sp_names, do_plot=False)
    d_eigs = read_eigs(titles, names, do_plot=False)
    plot_all(d_tps, d_sps, d_eigs, titles, args.class_cnt, max_lim=args.xlim, log=log)
    exit()