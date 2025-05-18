import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import torch
import argparse
import os
from collections import OrderedDict
from matplotlib import ticker
import string
import yaml

matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rc('font', **{'size':11})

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

def cumul(arr):
    return np.array([np.sum(arr[:i]) for i in range(1,len(arr)+1)])
def cumul_std(arr):
    return np.array([np.sqrt(np.sum(np.power(arr[:i],2))) for i in range(1,len(arr)+1)])
def trunc(values, decs=3):
    return np.trunc(values*10**decs)/(10**decs)

class PlotInfo():
    def __init__(self, name, label, color=None, linestyle=None):
        self.name = name
        self.kwargs = {'label':label}
        if color is not None:
            self.kwargs['color'] = color
        if linestyle is not None:
            self.kwargs['linestyle'] = linestyle

    def plot(self, ax, y, plot_max=False, cumulative=True, fix_x=None, xlim=None):
        #if plot_max:
        #    ax.axhline(np.sum(y), linestyle='dotted', color=self.kwargs.get('color'))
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

name2symbol = {'init': [r'epoch 0', 'C0'],
               'trained': [r'epoch 200', 'C1'],
               'pretrained': [r'$pretrained$', 'C1'],
               'init_eig': [r'$\mathcal{H}_{\theta(\emptyset)}$', 'C0'],
               'trained_eig': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'trained_eig_R': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'init_S_S': [r"$\hat f_{NTK_{\theta(\emptyset)},S}$", 'black'],
               'init_S_R': [r"$\hat f_{NTK_{\theta(\emptyset)},S'}$", 'navy'],
               'trained_S_S': [r"$\hat f_{NTK_{\theta(S)},S}$", 'deepskyblue'],
               'trained_S_R': [r"$\hat f_{NTK_{\theta(S)},S'}$", 'navy'],
               'init_dnn': [r'$\hat f_{DNN_{\theta(\emptyset)}}$', 'C0'],
               'trained_dnn': [r'$\hat f_{DNN_{\theta(S)}}$', 'C1'],
               'init_last': [r'$\mathcal{H}_{\theta(\emptyset)}$', 'C0'],
               'trained_last': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'aligned_last': [r'aligned', 'C2'],
               'init_last_eig': [r'$\mathcal{H}_{\theta(\emptyset)}$', 'C0'],
               'trained_last_eig': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'aligned_last_eig': [r'$\mathcal{H}_{\theta(S)}$', 'C2'],
               'trained_last_eig_R': [r'$\mathcal{H}_{\theta(S)}$', 'C1'],
               'init_last_S_S': [r"$\hat f_{NTK_{\theta(\emptyset)},S}$", 'black'],
               'init_last_S_R': [r"$\hat f_{NTK_{\theta(\emptyset)},S'}$", 'navy'],
               'trained_last_S_S': [r"$\hat f_{NTK_{\theta(S)},S}$", 'deepskyblue'],
               'trained_last_S_R': [r"$\hat f_{NTK_{\theta(S)},S'}$", 'navy'],
               'init_last_dnn': [r'$\hat f_{DNN_{\theta(\emptyset)}}$', 'C0'],
               'trained_last_dnn': [r'$\hat f_{DNN_{\theta(S)}}$', 'C1'],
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
               '30': ['epoch 30', 'C4'],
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
               '690_last': ['690', 'C1'],
               '740_last': ['740', 'C2'],
               '990_last': ['990', 'C3'],
               '690_last_dnn': ['690', 'C1'],
               '740_last_dnn': ['740', 'C2'],
               '990_last_dnn': ['990', 'C3']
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
            #ax.set_ylabel(r'$ || P_k \hat f ||_2^2/ || \hat f ||_2^2$')
            ax.set_ylabel(r'$\hat{Q}_k$')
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
        ax.set_ylabel(r'$\rho_k/\rho_1$')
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

def plot_all(out_name, tps, sps, accs, eigs, class_cnt=None, max_lim=None, tick=5, norm=False, eig_min=1e3, eig_max=1e8, alp=True, base_num=0):
    fig, axs = plt.subplots(1, 3, figsize=(10,1.9),gridspec_kw={'top':0.85, 'bottom': 0.15})
    plt.subplots_adjust(wspace=0.4)

    formatter = ticker.ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    log10 = np.log10(1/num_classes)
    formatter.set_powerlimits((log10-1, log10))

    e = [0, 1, 5, 30, 400]

    ax =axs[0]
    for i, (name, v) in enumerate(tps[0].items()):
        #x = name2plt[name].plot(ax, v, cumulative=False, plot_max=max_lim is not None, xlim=max_lim)
        ax.errorbar(np.arange(v.shape[1]) + 1, np.mean(v, axis=0), np.std(v, axis=0), color=f'C{i}', elinewidth=0.5, label=f'epoch {e[i]}' )
    ax.set_title(latex_transform('Target Projection',0 +base_num, alp=alp), y=-0.7)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height * 0.85])
    ax.set_xticks(list(np.arange(0, max_lim, max_lim // tick)) + [max_lim])
    ax.set_xlim(0, 200)

    ax.set_yticks(np.array([0, 0.25, 0.5, 0.75, 1]))
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(formatter)
    # ax.set_yscale('log')
    # ax.minorticks_off()
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    ax.set_xlabel('$k$')
    #ax.set_ylabel(r'$\Sigma_i^c \left< f^*| e_k \right>^2 / c\|f^*\|^2$')
    ax.set_ylabel(r'$Q^*_k/max(Q^*_k)$')

    #self projections
    ax =axs[1]
    for i, (name, v) in enumerate(sps[0].items()):
        #x = name2plt[name].plot(ax, v/max(v)/class_cnt, cumulative=False, plot_max=max_lim is not None, xlim=max_lim)
        ax.errorbar(np.arange(v.shape[1]) + 1, np.mean(v, axis=0), np.std(v, axis=0), color=f'C{i}', elinewidth=0.5)
    ax.set_title(latex_transform('Self Projection',1 +base_num, alp=alp), y=-0.7)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height * 0.85])
    ax.set_xticks(list(np.arange(0, max_lim, max_lim // tick)) + [max_lim])
    ax.set_yticks(np.array([0, 0.25, 0.5, 0.75, 1]))
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(formatter)
    # ax.set_yscale('log')
    # ax.minorticks_off()
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    ax.set_xlabel('$k$')
    #ax.set_ylabel(r'$ \Sigma_i^c \left< \hat f_i | e_k \right>^2/c$')
    ax.set_ylabel(r'$\hat{Q}_k/max(\hat{Q}_k)$')
    ax.set_xlim(0, 200)

    #eig
    ax =axs[2]
    for i, (name, v) in enumerate(eigs[0].items()):
        ax.errorbar(np.arange(v.shape[1]) + 1, np.mean(v, axis=0), np.std(v, axis=0), color=f'C{i}', elinewidth=0.5)
        #if norm:
        #    x = name2plt[name].plot(ax, v/v[0], cumulative=False, xlim=max_lim)
        #else:
        #    x = name2plt[name].plot(ax, v, cumulative=False, xlim=max_lim)
    ax.set_title(latex_transform('Eigenvalue',2 +base_num, alp=alp), y=-0.7)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height*0.85])
    ax.set_xlabel('$k$')
    if True:
        ax.set_ylim(1e-6,1.05)
    else:
        ax.set_ylim(eig_min, eig_max)
    ax.set_xticks(list(np.arange(0, max_lim, max_lim // tick)) + [max_lim])
    #ax.set_yscale('log')
    ax.minorticks_off()
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    if norm:
        ax.set_ylabel(r'$\rho_k/\rho_2$')
    else:
        ax.set_ylabel(r'$\rho_k$')
    ax.set_xlim(0, 200)


    handles, labels = axs[0].get_legend_handles_labels()
    print(labels)
    labels = [label + f' ({int(acc*100)}%)' for label, acc in zip(labels, accs)]
    print(accs, len(labels))
    fig.legend(handles, labels, loc='upper center', ncol=len(names), frameon=False, columnspacing=1, handlelength=1,)
    fig.savefig(f'plot/{out_name}',dpi=300, bbox_inches='tight')
    plt.close(fig)

def read_tps(titles, names, repeats, do_plot=True, xlim=250):
    dicts = []
    for title in titles:
        d = OrderedDict()
        for name in names:
            d[name] = []
            for repeat_name in repeats:
                d[name].append(np.load(f'{args.output}/examples/data/{repeat_name}{title}/{name}_tp.npy'))
                d[name][-1] /= max(d[name][-1])
            for i, arr in enumerate(d[name]):
                if len(arr) < xlim:
                    d[name][i] = np.concatenate([arr, np.zeros(xlim-len(arr))])
            print([x.shape for x in d[name]])
            d[name] = np.stack(d[name])
            print(d[name], name)
        dicts.append(d)

    return dicts

def read_sps(titles, names, repeats, do_plot=True, xlim=250):
    dicts = []
    norm_dicts = []
    accs = []
    losses = []
    ckas = []
    for title in titles:
        d = OrderedDict()
        norm_d = {}
        acc = []
        loss = []
        cka = []
        for name in names:
            d[name] = []
            for repeat_name in repeats:
                d[name].append(np.load(f'{args.output}/data/{repeat_name}{title}/{name}.npy'))
                with open(f'{args.output}/examples/data/{repeat_name}{title}/{name}.yaml', 'r') as stream:
                    yaml_dict = yaml.load(stream, yaml.SafeLoader)
                print(yaml_dict)
                acc.append(yaml_dict['acc'])
                loss.append(yaml_dict['loss'])
                #cka.append(yaml_dict.get('cka'))
                norm_d[name] = float(yaml_dict['norm'])
                d[name][-1] /= max(d[name][-1])
            for i, arr in enumerate(d[name]):
                if len(arr) < xlim:
                    d[name][i] = np.concatenate([arr, np.zeros(xlim-len(arr))])
            d[name] = np.stack(d[name])
        acc = np.array(acc).reshape(5,3)
        loss = np.array(loss)
        #cka = np.array(cka)
        print(f'{title}', 'acc/loss', np.std(acc), np.std(loss))
        accs = trunc(np.mean(acc,axis=1),3)
        losses.append(trunc(np.mean(loss),4))
        #ckas.append(np.mean(cka))
        dicts.append(d)
        norm_dicts.append(norm_d)

    return dicts, accs

def read_eigs(titles, names, repeats, do_plot=True, xlim=250):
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
                d[name][i] /= d[name][i][1]
            d[name] = np.stack(d[name])
        dicts.append(d)
    if do_plot:
        plot_eigs(titles, names, dicts)

    return dicts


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

    arr = [
            ['fig7', 'fig7', 250, 5, False, 100, ['','0','1']],
    ]


    #xlim = 50
    #tick=5

    for out_name, filename, xlim, tick, alp, num_classes, prefixs in arr:
        titles = [filename]

        names = ['init_last', '1_last', '5_last', '30_last', 'trained_last']
        sp_names = ['init_last_dnn', '1_last_dnn', '5_last_dnn', '30_last_dnn', 'trained_last_dnn']

        d_tps = read_tps(titles, names, prefixs, do_plot=False)
        d_sps, accs = read_sps(titles, sp_names, prefixs, do_plot=False)
        d_eigs = read_eigs(titles, names, prefixs, do_plot=False)
        plot_all(out_name, d_tps, d_sps, accs, d_eigs, num_classes, max_lim=xlim, tick=tick, norm=True, alp=alp)

    #plot_all(d_tps, d_sps, d_eigs, 10, max_lim=xlim, tick=tick, norm=False, eig_min=1e3, eig_max=2e8, alp=False)
    #read_learnabilities(titles, names, xlim=xlim)
    exit()