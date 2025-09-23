import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import torch
import argparse
import os
from collections import OrderedDict
import string
import yaml
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rc('font', **{'size':10})

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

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

def exp_format(d_lr):
    s = f"{d_lr: .1e}"
    return s[:-2] + s[-1]

def cumul(arr):
    return np.array([np.sum(arr[:i]) for i in range(1,len(arr)+1)])
def cumul_std(arr):
    return np.array([np.sqrt(np.sum(np.power(arr[:i],2))) for i in range(1,len(arr)+1)])
def trunc(values, decs=3):
    return np.trunc(values*10**decs)/(10**decs)

def d_lr_from_pref(ntps, nsps, neigs, c=10):
    #leftover = np.sum(nsps[0])
    eigs = np.copy(neigs[1:])
    sps = np.copy(nsps[1:])
    #print('leftover', leftover)
    #print(sps.shape, eigs.shape)
    #print(np.sum(sps), np.sum(eigs))
    if len(sps) < len(eigs):
        eigs = eigs[:len(sps)]
        eigs += np.sum(eigs[len(sps):])/len(sps)
    elif len(sps) > len(eigs):
        sps = sps[:len(eigs)]
        sps += np.sum(sps[len(eigs):])/len(eigs)
    #print('sps', sum(sps))
    #sps += leftover/len(sps)
    #for i in range(c-1):
    #    sps[i] += leftover/(c-1)
    #sps  /= np.sum(sps)
    eigs /= np.sqrt(np.sum(np.power(eigs, 2)))
    print(np.sum(np.power(eigs,2)))
    print(np.sum(sps), np.sum(sps[:10]), np.sum(eigs[:10]), np.sum(sps[:10])*np.sum(eigs[:10]))
    #print(np.sum(sps[:10]) * np.sum(eigs[:10]))
    #print(np.sum(eigs[:100]))
    #print(sps[:100] * eigs[:100])
    #print(np.sqrt(c-1) * np.sum(sps[:10] * eigs[:10]))
    #print(np.sqrt(c-1) * np.sum(sps[10:] * eigs[10:]))
    print(sps[:10])
    return np.sqrt(c-1) * np.sum(sps * eigs)

class PlotInfo():
    def __init__(self, name, label, color=None, linestyle=None):
        self.name = name
        self.kwargs = {'label':label}
        if color is not None:
            self.kwargs['color'] = color
        if linestyle is not None:
            self.kwargs['linestyle'] = linestyle

    def plot(self, ax, y, plot_max=False, cumulative=True, fix_x=None, xlim=None):
        if plot_max:
            ax.axhline(np.sum(y), linestyle='dotted', color=self.kwargs.get('color'))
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
            ax.plot(np.arange(len(y_out))+1,y_out,**self.kwargs)

        return np.arange(len(y_out)) + 1

name2symbol = {'init': [r'init', 'C2'],
               'trained': [r'epoch 5000', 'C3'],
               'pretrained': [r'$pretrained$', 'C1'],
               'init_eig': [r'$\mathcal{H}_{\theta(\emptyset)}$', 'C0'],
               'trained_eig': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'trained_eig_R': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'init_S_S': [r"$\hat f_{NTK_{\theta(\emptyset)},S}$", 'black'],
               'init_S_R': [r"$\hat f_{NTK_{\theta(\emptyset)},S'}$", 'navy'],
               'trained_S_S': [r"$\hat f_{NTK_{\theta(S)},S}$", 'deepskyblue'],
               'trained_S_R': [r"$\hat f_{NTK_{\theta(S)},S'}$", 'navy'],
               'init_dnn': [r'$\hat f_{DNN_{\theta(\emptyset)}}$', 'C2'],
               'trained_dnn': [r'$\hat f_{DNN_{\theta(S)}}$', 'C3'],
               'init_last': [r'$\mathcal{H}_{\theta(\emptyset)}$', 'C2'],
               'trained_last': [r'$\mathcal{H}_{\theta(S)}$', 'C3'],
               'aligned_last': [r'aligned', 'C2'],
               'init_last_eig': [r'$\mathcal{H}_{\theta(\emptyset)}$', 'C0'],
               'trained_last_eig': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'aligned_last_eig': [r'$\mathcal{H}_{\theta(S)}$', 'C2'],
               'trained_last_eig_R': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'init_last_S_S': [r"$\hat f_{NTK_{\theta(\emptyset)},S}$", 'black'],
               'init_last_S_R': [r"$\hat f_{NTK_{\theta(\emptyset)},S'}$", 'navy'],
               'trained_last_S_S': [r"$\hat f_{NTK_{\theta(S)},S}$", 'deepskyblue'],
               'trained_last_S_R': [r"$\hat f_{NTK_{\theta(S)},S'}$", 'navy'],
               'init_last_dnn': [r'$\hat f_{DNN_{\theta(\emptyset)}}$', 'C2'],
               'trained_last_dnn': [r'$\hat f_{DNN_{\theta(S)}}$', 'C3'],
               'aligned_last_dnn': [r'$\hat f_{DNN_{\theta(S)}}$', 'C2'],
               'tr_init': ['init', 'C0'],
               'tr_trained': ['pretrained', 'C1'],
               'tr_trained_eig': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'tr_trained_eig_R': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'tr_init_S_S': [r"$\hat f_{NTK_{\theta(\emptyset)},S}$", 'black'],
               'tr_init_S_R': [r"$\hat f_{NTK_{\theta(\emptyset)},S'}$", 'navy'],
               'tr_trained_S_S': [r"$\hat f_{NTK_{\theta(S)},S}$", 'deepskyblue'],
               'tr_trained_S_R': [r"$\hat f_{NTK_{\theta(S)},S'}$", 'navy'],
               'tr_init_dnn': [r'$\hat f_{DNN_{\theta(\emptyset)}}$', 'red'],
               'tr_trained_dnn': [r'$\hat f_{DNN_{\theta(S)}}$', 'red'],
               '1': ['epoch 1', 'C2'],
               '5': ['epoch 5', 'C3'],
               '1_eig': ['epoch 1', 'C2'],
               '5_eig': ['5', 'C2'],
               '5_S_S': ["5", 'black'],
               '5_S_R': ["5", 'navy'],
               '1_dnn': ["1", 'C2'],
               '5_dnn': ["5", 'C3'],
               '10': ['10', 'C3'],
               '10_eig': ['10', 'C3'],
               '10_S_S': ["10", 'black'],
               '10_S_R': ["10", 'navy'],
               '10_dnn': ["10", 'C3'],
               '30': ['30', 'C4'],
               '30_eig': ['30', 'C4'],
               '30_S_S': ["30", 'black'],
               '30_S_R': ["30", 'navy'],
               '30_dnn': ["30", 'C4'],
               '100': ['100', 'C5'],
               '100_eig': ['100', 'C5'],
               '100_S_S': ["100", 'black'],
               '100_S_R': ["100", 'navy'],
               '100_dnn': ["100", 'C5'],
               '500': ['500', 'C5'],
               '500_eig': ['500', 'C5'],
               '500_S_S': ["500", 'black'],
               '500_S_R': ["500", 'navy'],
               '500_dnn': ["500", 'C5'],
               'rescaled': ['rescaled', 'C6'],
               'rescaled_eig': ['rescaled', 'C6'],
               'rescaled_S_S': ["rescaled", 'black'],
               'rescaled_S_R': ["rescaled", 'navy'],
               'rescaled_dnn': ["rescaled", 'C6'],
               'epoch_100_last': ['epoch 100', 'C0'],
               'epoch_1000_last': ['epoch 1000', 'C1'],
               'epoch_800_last': ['800', 'C0'],
               '200_last': ['step 200', 'C3'],
               '690_last': ['690', 'C1'],
               '740_last': ['740', 'C2'],
               '800_last': ['800', 'C0'],
               '1000_last': ['1000', 'C2'],
               '2900_last': ['2900', 'C3'],
               '3000_last': ['step 3000', 'C4'],
               'epoch_100_last_dnn': ['epoch 100', 'C0'],
               'epoch_1000_last_dnn': ['epoch 1000', 'C1'],
               'epoch_800_last_dnn': ['800', 'C0'],
               '200_last_dnn': ['step 200', 'C3'],
               '690_last_dnn': ['690', 'C1'],
               '740_last_dnn': ['740', 'C2'],
               '990_last_dnn': ['990', 'C3'],
               '1000_last_dnn': ['1000', 'C2'],
               '2900_last_dnn': ['2900', 'C3'],
               '3000_last_dnn': ['step 3000', 'C4'],
               }
add_d = {}
for k, v in name2symbol.items():
    ks = k.split('_')
    k = '_'.join(ks[:1] + ['last'] + ks[1:])
    add_d[k] = v
name2symbol = {**name2symbol, **add_d}

for lr in ['1e-01', '1e-02', '1e-03', '1e-04', '1e-05', '1e-06']:
    name2symbol[lr] = [lr, None]
    name2symbol[lr +'_eig'] = [lr, None]
    name2symbol[lr + '_S_S'] = [lr, None]
    name2symbol[lr + '_S_R'] = [lr, None]
    name2symbol[lr + '_dnn'] = [lr, None]
name2plt = {}
for name, arr in name2symbol.items():
    name2plt[name] = PlotInfo(name, *arr)

class Info():
    def __init__(self):
        self.cnt = 0
        self.dnn_acc = 0
        self.dnn_loss = 0
        self.ntk_acc = 0
        self.ntk_loss = 0
        self.ntk_norm = 0
        self.dnn_norm = 0

    def add(self, ntk, dnn, y):
        self.ntk_acc += self.acc(ntk,y)
        self.dnn_acc += self.acc(dnn,y)
        self.ntk_loss += self.loss(ntk,y)
        self.dnn_loss += self.loss(dnn,y)
        self.cnt += 1

    def loss(self, x, y):
        return np.power(x-y,2)

    def acc(self,x,y):
        return (x*y > 0).astype('float')

    def pp(self, *xs):
        return ['%s' % float('%.1g' % x) for x in xs]

    def get(self):
        return self.pp(self.ntk_acc/self.cnt, self.dnn_acc/self.cnt, self.ntk_loss/self.cnt, self.dnn_loss/self.cnt)

def repeats(repeat):
    if repeat == 1:
        return 1
    else:
        return repeat - 1

def plot_tps(titles, names, dicts):
    fig, axs = plt.subplots(1, len(titles), figsize=(10,2),gridspec_kw={'top':0.85})
    for i, (ax, title, d) in enumerate(zip(axs, titles, dicts)):
        for name in names:
            x = name2plt[name].plot(ax, d[name])
        ax.set_title(title)
        box = ax.get_position()
        ax.set_position([box.x0, box.y0,
                         box.width, box.height*0.85])
        ax.set_xticks(list(np.arange(0,len(x),len(x)//4))+[len(x)])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_ylim(0,1)
        #ax.set_yscale('log')
        #ax.minorticks_off()
        ax.set_xlabel('$k$')
        if i != 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(r'$ || P_k f^* ||_2^2/ || f^* ||_2^2$')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(names), frameon=False)
    fig.savefig('plot/true_projections',dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_sps(titles, names, dicts, norm_dicts):
    fig, axs = plt.subplots(1, len(titles), figsize=(10,2),gridspec_kw={'top':0.85}, constrained_layout=False)
    plt.subplots_adjust(wspace=0.4)
    for i, (ax, title, d, norm_d) in enumerate(zip(axs, titles, dicts, norm_dicts)):
        max_norm = 0
        for name in names:
            max_norm = min(max(max_norm, norm_d[name]),5)
            x = name2plt[name].plot(ax, d[name], norm=norm_d[name])
        ax.set_title(title)
        box = ax.get_position()
        ax.set_position([box.x0, box.y0,
                         box.width, box.height*0.85])
        ax.set_xticks(list(np.arange(0,len(x),len(x)//4))+[len(x)])
        ax.set_yticks(np.linspace(0,round(max_norm),5))
        #ax.set_yscale('log')
        #ax.minorticks_off()
        ax.set_xlabel('$k$')
        ax.set_ylabel(r'$|| P_k \hat f ||_2^2$')

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(names), frameon=False)
    fig.savefig('plot/self_projections',dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_sps_normalized(titles, names, dicts):
    fig, axs = plt.subplots(1, len(titles), figsize=(10,2),gridspec_kw={'top':0.85})
    for i, (ax, title, d) in enumerate(zip(axs, titles, dicts)):
        for name in names:
            x = name2plt[name].plot(ax, d[name])
        ax.set_title(title)
        box = ax.get_position()
        ax.set_position([box.x0, box.y0,
                         box.width, box.height*0.85])
        ax.set_xticks(list(np.arange(0,len(x),len(x)//4))+[len(x)])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_ylim(0,1)
        #ax.set_yscale('log')
        #ax.minorticks_off()
        ax.set_xlabel('$k$')
        if i != 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(r'$ || P_k \hat f ||_2^2/ || \hat f ||_2^2$')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(names), frameon=False)
    fig.savefig('plot/self_projections_normalized',dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_eigs(titles, names, dicts):
    fig, axs = plt.subplots(1, len(titles), figsize=(10,2),gridspec_kw={'top':0.85})
    plt.subplots_adjust(wspace=0.3)
    for i, (ax, title, d) in enumerate(zip(axs, titles, dicts)):
        for name in names:
            x = name2plt[name].plot(ax, d[name], cumulative=False)
        ax.set_title(title)
        box = ax.get_position()
        ax.set_position([box.x0, box.y0,
                         box.width, box.height*0.85])
        ax.set_xticks(list(np.arange(0,len(x),len(x)//4))+[len(x)])
        ax.set_yscale('log')
        ax.minorticks_off()
        ax.set_ylabel(r'$\rho_k/\rho_0$')
        #ax.set_ylim(1e-8,1e5)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(names), frameon=False)
    fig.savefig('plot/eigenvalues',dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_table(data, rows, cols, title):
    plt.close()
    fig, ax = plt.subplots()

    # hide axes
    fig.patch.set_visible(False)
    ax.axis('off')
    ax.axis('tight')

    ax.table(data, rowLabels=rows, colLabels=cols)

    fig.tight_layout()
    fig.savefig(f'plot/table_{title}', bbox_inches='tight')
    plt.close(fig)

def add_subplot_axes(ax,rect,axisbg='w'):
    fig = plt.gcf()
    box = ax.get_position()
    width = box.width
    height = box.height
    inax_position  = ax.transAxes.transform(rect[0:2])
    transFigure = fig.transFigure.inverted()
    infig_position = transFigure.transform(inax_position)
    x = infig_position[0]
    y = infig_position[1]
    width *= rect[2]
    height *= rect[3]  # <= Typo was here
    #subax = fig.add_axes([x,y,width,height],facecolor=facecolor)  # matplotlib 2.0+
    subax = fig.add_axes([x,y,width,height])
    x_labelsize = subax.get_xticklabels()[0].get_size()
    y_labelsize = subax.get_yticklabels()[0].get_size()
    x_labelsize *= rect[2]**0.5
    y_labelsize *= rect[3]**0.5
    subax.xaxis.set_tick_params(labelsize=x_labelsize)
    subax.yaxis.set_tick_params(labelsize=y_labelsize)
    return subax

def create_inset(ax_old, sps, max_lim, class_cnt, eig=False, loc= [0.57, 0.15, 0.4, 0.35]):
    #ax = inset_axes(ax_old, width="40%", height="40%", loc="lower right")
    ax = add_subplot_axes(ax_old, loc)
    ax.plot(np.arange(len(sps))+1, sps[:,0]/100,label='Train')
    ax.plot(np.arange(len(sps))+1, sps[:,1]/100,label='Test')

    ax.set_xscale('log')
    ax.set_xticks([1,10,100,1000])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylim(0, 1.05)
    ax.axvline(200, color='C2', linestyle='dotted')
    ax.axvline(3000, color='C3', linestyle='dotted')
    ax.legend(loc='upper left', handlelength=0.3, fontsize=5, frameon=True)
    ax.xaxis.set_tick_params(labelbottom=True, bottom=True)
    ax.yaxis.set_tick_params(labelleft=False, left=True)


def plot_all(filename, tps, sps, accs, accs_arr, eigs, class_cnt=None, max_lim=None, d_lrs=[], alp=True, tick=5, norm=True,
             eig_min=1e3, eig_max=1e8, base_num=0, loc=None, log=False):
    fig, axs = plt.subplots(1, 3, figsize=(10,2),gridspec_kw={'top':0.95, 'bottom': 0.15})
    plt.subplots_adjust(wspace=0.4)

    e = ['epoch 200', 'epoch 3000']

    ax =axs[0]
    #for name, v in tps.items():
    #    x = name2plt[name].plot(ax, v, plot_max=max_lim is not None, xlim=max_lim)
    for i, (name, v) in enumerate(tps[0].items()):
        ax.errorbar(np.arange(v.shape[1])+1, np.mean(v,axis=0), np.std(v,axis=0), color=f'C{i+2}', label=f'{e[i]}', elinewidth=0.1)
    ax.set_title(latex_transform('Target Projection',0 +base_num, alp=alp), y=-0.5)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height * 0.85])
    #ax.set_xticks([1,10,100,1000])
    #ax.set_xscale('log')
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylim(0, 1.05)
    ax.set_xlim(1,200)
    if log:
        ax.set_xscale('log')
        ax.set_xticks([1, 10, 100])
        ax.set_xlim(1, max_lim)
    else:
        ax.set_xlim(0, max_lim)
    # ax.set_yscale('log')
    # ax.minorticks_off()
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    ax.set_xlabel('$k$')
    ax.set_ylabel(r'$\Pi^*(k)$')

    #self projections
    ax =axs[1]
    #for name, v in sps.items():
    #    x = name2plt[name].plot(ax, v, plot_max=max_lim is not None, xlim=max_lim)
    for i, (name, v) in enumerate(sps[0].items()):
        ax.errorbar(np.arange(v.shape[1])+1, np.mean(v,axis=0), np.std(v,axis=0), color=f'C{i+2}', elinewidth=0.1)
    ax.set_title(latex_transform('Self Projection',1 +base_num, alp=alp), y=-0.5)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height * 0.85])
    if log:
        ax.set_xscale('log')
        ax.set_xticks([1, 10, 100])
        ax.set_xlim(1, max_lim)
    else:
        ax.set_xticks(list(np.arange(0, max_lim, max_lim // tick)) + [max_lim])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    #ax.set_xticks([1,10,100,1000])
    #ax.set_xscale('log')
    ax.set_ylim(0, 1.05)
    # ax.set_yscale('log')
    # ax.minorticks_off()
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    ax.set_xlabel('$k$')
    ax.set_ylabel(r'$\hat{\Pi}(k)$')
    ax.set_xlim(1,200)

    create_inset(ax, accs_arr, None, class_cnt)

    #eig
    ax =axs[2]
    for i, (name, v) in enumerate(eigs[0].items()):
        ax.errorbar(np.arange(v.shape[1])+1, np.mean(v,axis=0), np.std(v,axis=0), color=f'C{i+2}', elinewidth=0.1)
    #for name, v in eigs.items():
    #    if norm:
    #        x = name2plt[name].plot(ax, v/v[0], cumulative=False, xlim=max_lim)
    #    else:
    #        x = name2plt[name].plot(ax, v, cumulative=False, xlim=max_lim)
    ax.set_title(latex_transform('Eigenvalue',2 +base_num, alp=alp), y=-0.5)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height*0.85])
    ax.set_xlabel('$k$')
    #ax.set_xticks([1,10,100,1000])
    #ax.set_xscale('log')
    if norm:
        ax.set_ylim(1e-5,1e0)
    else:
        ax.set_ylim(eig_min, eig_max)
    ax.set_yscale('log')
    ax.minorticks_off()
    if log:
        ax.set_xscale('log')
        ax.set_xticks([1, 10, 100])
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    if norm:
        ax.set_ylabel(r'$\rho_k/\rho_1$')
    else:
        ax.set_ylabel(r'$\rho_k$')
    ax.set_xlim(1,200)

    handles, labels = axs[0].get_legend_handles_labels()
    #fig.legend(handles, labels, loc='upper center', ncol=len(names), frameon=False)


    #new_handles = [tuple([handles[i+k*size] for k in range(len(titles))]) for i in range(size)]
    #handles, labels = axs[0].get_legend_handles_labels()
    new_handles = [tuple(ax.plot([],[], ' '))[0]] + handles
    #leg=fig.legend(new_handles, labels, loc='lower right', ncol=len(tps[0])+1, frameon=True,
    #               columnspacing = 1, handlelength = 1, bbox_to_anchor = (0.05, 0.85, 0.55, 0.3))
    #print(new_handles)
    #exit()
    #ps = [ax.plot([0],[0], color='black', linestyle=style)[0] for _, style in zip(titles, linst)]
    ps = handles
    #legend1 = plt.legend(ps, [title for title in titles], ncol=len(titles), loc=(-0.55,1.1))
    #exit()
    '''
    legend1 = plt.legend(ps, [f'{title} ({str(acc*100)[:4]}%)' for title, acc in zip(labels,accs)], ncol=len(labels), loc='lower center',
                         columnspacing=1, handlelength=1, bbox_to_anchor=(-5.0, 2.83, 2.0, 0.3))
    '''
    print(labels, accs, d_lrs)
    legend1 = ax.legend(ps, [f'{e} ({str(acc * 100)[:4]}%), [{exp_format(d_lr)}]' for e, acc, d_lr in
                              zip(labels, accs, d_lrs)], ncol=len(labels), loc='lower center',
                         columnspacing=1, handlelength=1, bbox_to_anchor=(-2.0, 1.0, 2.0, 0.3), fontsize='10')
    print(ps, len(ps))
    print(labels)
    print(accs)
    print(legend1)
    fig.add_artist(legend1)

    fig.savefig(f'plot/{filename}', dpi=300, bbox_inches='tight')
    plt.close(fig)

def read_tps(titles, names, repeats, do_plot=True, xlim=512):
    dicts = []
    for title in titles:
        d = OrderedDict()
        for name in names:
            d[name] = []
            for repeat_name in repeats:
                d[name].append(np.load(f'{args.output}/examples/data/{repeat_name}{title}/{name}_tp.npy'))
            for i, arr in enumerate(d[name]):
                if len(arr) < xlim:
                    d[name][i] = np.concatenate([arr, np.zeros(xlim-len(arr))])
                d[name][i] = cumul(d[name][i])
            print([x.shape for x in d[name]])
            d[name] = np.stack(d[name])
            print(d[name], name)
        dicts.append(d)

    return dicts

def read_sps(titles, names, repeats, do_plot=True, xlim=512):
    dicts = []
    norm_dicts = []
    accs = []
    losses = []
    d_lrs = []
    for title in titles:
        d = OrderedDict()
        norm_d = {}
        acc = []
        loss = []
        d_lr = []
        for name in names:
            d[name] = []
            for repeat_name in repeats:
                d[name].append(np.load(f'{args.output}/examples/data/{repeat_name}{title}/{name}.npy'))
                with open(f'{args.output}/examples/data/{repeat_name}{title}/{name}.yaml', 'r') as stream:
                    yaml_dict = yaml.load(stream, yaml.SafeLoader)
                print(yaml_dict)
                acc.append(yaml_dict['acc'])
                loss.append(yaml_dict['loss'])
                d_lr.append(yaml_dict.get('d_lr'))
                norm_d[name] = float(yaml_dict['norm'])
            for i, arr in enumerate(d[name]):
                if len(arr) < xlim:
                    d[name][i] = np.concatenate([arr, np.zeros(xlim-len(arr))])
                d[name][i] = cumul(d[name][i])
            d[name] = np.stack(d[name])
        acc = np.array(acc).reshape(2,3)
        loss = np.array(loss)
        d_lr = np.array(d_lr).reshape(2,3)
        print(f'{title}', 'acc/loss/d_lr', np.std(acc), np.std(loss), np.std(d_lr))
        accs = trunc(np.mean(acc,axis=1),3)
        losses.append(trunc(np.mean(loss),4))
        d_lrs.append(np.mean(d_lr,axis=1))
        dicts.append(d)
        norm_dicts.append(norm_d)
    return dicts, accs, d_lrs[0]

def read_eigs(titles, names, repeats, do_plot=True, xlim=512):
    dicts = []
    for title in titles:
        d = OrderedDict()
        for name in names:
            d[name] = []
            for repeat_name in repeats:
                e = np.load(f'{args.output}/examples/data/{repeat_name}{title}/{name}_eig.npy')
                #if xlim is not None:
                #    e = np.clip(e[:xlim] / (e[0]), a_min=None, a_max=None)
                d[name].append(e)
            for i, arr in enumerate(d[name]):
                if len(arr) < xlim:
                    d[name][i] = np.concatenate([arr, np.zeros(xlim-len(arr))])
                d[name][i] /= d[name][i][0]
            d[name] = np.stack(d[name])
        dicts.append(d)
    if do_plot:
        plot_eigs(titles, names, dicts)

    return dicts

def read_accs(titles, names, do_plot=True, xlim=None):
    dicts = []
    for title in titles:
        accs = []
        with open(f'{args.output}/examples/data/{title}/report', 'r') as f:
            for line in f:
                accs.append([float(x) for x in line.strip().split()])
    return np.array(accs)[:,1:3]


def single_run(file_name, titles, xlim, names, sp_names, repeats, class_cnt, alp, loc):
    d_tps = read_tps(titles, names, repeats, do_plot=False)
    d_sps, accs, d_lrs = read_sps(titles, sp_names, repeats, do_plot=False)
    d_eigs = read_eigs(titles, names, repeats, do_plot=False)
    accs_arr = read_accs(titles, names)
    #d_lrs = []
    #for tp, sp, eig in zip(d_tps.values(), d_sps.values(), d_eigs.values()):
    #    d_lrs.append(d_lr_from_pref(tp, sp, eig, class_cnt))
    plot_all(file_name, d_tps, d_sps, accs, accs_arr, d_eigs, class_cnt, d_lrs=d_lrs, loc=loc, max_lim=xlim, alp=alp, log=log)
    #plot_all(d_tps, d_sps, d_eigs, 10, max_lim=xlim, tick=tick, norm=False, eig_min=1e-1, eig_max=2e6)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--worker_cnt", help="total workers", type=int, default=1)
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.getcwd())
    parser.add_argument("-m", "--modelfile", help="model_file", type=str, default='base.data')
    parser.add_argument("-d", "--d", help="plot_dnn", type=bool, default=True)
    parser.add_argument("-t", "--use_train", help="use_train_set", type=bool, default=False)
    parser.add_argument("-p", "--use_prev", help="use_train_set", type=bool, default=False)
    parser.add_argument("-r", "--repeats", help="repeats", type=int, default=2)
    parser.add_argument("-e", "--exp_name", help="exp_name", type=str, default='ww')
    parser.add_argument("-s", "--train_set", help="train_set", type=bool, default=True)
    args = parser.parse_args()

    the_arr = [
                ['fig12',
                 ['fig12'],
                 200,
                 ['200_last', '3000_last'],
                 ['200_last_dnn', '3000_last_dnn'],
                 ['', '0', '1'],
                 97,
                 False,
                 [0.57, 0.63, 0.4, 0.35]
                 ],
    ]

    log = False
    aylims = [0.0, 1.05]
    bylims = [0.0, 1.05]
    ayticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    byticks = [0.0, 0.25, 0.5, 0.75, 1.0]


    for arr in the_arr:
        single_run(*arr)
