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
print(device)

def exp_format(d_lr):
    s = f"{d_lr: .1e}"
    return s[:-2] + s[-1]

def latex_transform(title, i = 0, alp=False):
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
    def __init__(self, name, label, color=None):
        self.name = name
        self.kwargs = {'label':label}
        if color is not None:
            self.kwargs['color'] = color

    def plot(self, ax, y, plot_max=False, cumulative=True, fix_x=None, xlim=None, linestyle='solid', alpha=1, color=None):
        if plot_max:
            ax.axhline(np.sum(y), linestyle='dashed', color=color if color is not None else self.kwargs.get('color'), alpha=0.8, linewidth=0.9)
        if fix_x is not None:
            #print(fix_x-y.shape[-1])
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
            kwargs = {**self.kwargs}
            if color is not None:
                kwargs['color'] = color
            ax.plot(np.arange(len(y_out))+1,y_out,linestyle=linestyle,alpha=alpha,**kwargs)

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


def plot_all(file_name, tps, sps, accs, eigs, titles, class_cnt=None, max_lim=None, log=False, alp=True,
             aylims=[0.65,1.05], bylims=[0.75, 1.05], ayticks=[0.7, 0.8, 0.9, 1.0], byticks=[0.8,0.9,1.0], ticks='full', d_lrs=None, coloring=True):
    fig, axs = plt.subplots(1, 3, figsize=(10,2),gridspec_kw={'top':0.95, 'bottom': 0.15})
    plt.subplots_adjust(wspace=0.4)
    linst = ['solid', 'dashed', 'dotted']
    ax =axs[0]
    for i, tp in enumerate(tps):
        for name, v in tp.items():
            ax.errorbar(np.arange(v.shape[1])+1, np.mean(v,axis=0), np.std(v,axis=0), color=f'C{i}')
    ax.set_title(latex_transform('Target projection',0,alp=alp), y=-0.55)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height * 0.85])
    if ticks == 'full':
        if len(v.shape) == 1:
            tot_cnt = len(v)
        else:
            tot_cnt = len(v[0])
        ax.set_xticks([0, tot_cnt//2, tot_cnt, 4*tot_cnt//2 , 2*tot_cnt])
        ax.set_xlim(0, tot_cnt)
    elif ticks == 'zoom':
        ax.set_xticks([0, class_cnt//2, class_cnt, 3*class_cnt//2 , 2*class_cnt])
        ax.set_xlim(0, 2*class_cnt)
    elif ticks == 'sfh':
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        ax.set_xlim(0, 512)
        aylims = [0.3, 1.35]
        ayticks = np.array([0.0, 0.25, 0.5, 0.75, 1.0]) + 0.3
    elif isinstance(ticks, int):
        ax.set_xticks([0, ticks//4, ticks//2, 3*ticks//4 , ticks])
        ax.set_xlim(0, ticks)
    else:
        ax.set_xticks([class_cnt//2, class_cnt, class_cnt + class_cnt//2])
        ax.set_xlim(class_cnt//2, class_cnt + class_cnt//2)
    #ax.set_xticks([0, 5, class_cnt, class_cnt + class_cnt])
    #ax.set_xlim(0, 2*class_cnt)
    #max_lim=512
    #if class_cnt == 100:
    #    aylims = np.array(aylims) -0.3
    #    ayticks = np.array(ayticks) - 0.3
    ax.set_yticks(ayticks)
    ax.set_ylim(*aylims)
    if log:
        ax.set_xscale('log')
        ax.set_xticks([1, 10, 100, 1000, 10000])
        ax.set_xlim(1, max_lim)
    # ax.minorticks_off()
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    ax.set_xlabel('$k$')
    #ax.set_ylabel(r'$ || P_k f^* ||_2^2/ || f^* ||_2^2$')
    ax.set_ylabel(r'$\Pi^*(k)$')

    #self projections
    ax =axs[1]
    for i, sp in enumerate(sps):
        for name, v in sp.items():
            ax.errorbar(np.arange(v.shape[1])+1, np.mean(v,axis=0), np.std(v,axis=0), color=f'C{i}')
    ax.set_title(latex_transform('Self projection',1,alp=alp), y=-0.55)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height * 0.85])
    #if class_cnt == 100:
    #    bylims[0] = 0.65
    #    byticks = [0.7] + byticks
    #ax.set_xticks([class_cnt//2, class_cnt, class_cnt + class_cnt])
    if ticks == 'full':
        if len(v.shape) == 1:
            tot_cnt = len(v)
        else:
            tot_cnt = len(v[0])
        ax.set_xticks([0, tot_cnt//2, tot_cnt, 4*tot_cnt//2 , 2*tot_cnt])
        ax.set_xlim(0, tot_cnt)
    elif ticks == 'zoom':
        ax.set_xticks([0, class_cnt//2, class_cnt, 3*class_cnt//2 , 2*class_cnt])
        ax.set_xlim(0, 2*class_cnt)
    elif ticks == 'sfh':
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        ax.set_xlim(0, 512)
        bylims = [0.0, 1.05]
        byticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    elif isinstance(ticks, int):
        ax.set_xticks([0, ticks // 4, ticks // 2, 3 * ticks // 4, ticks])
        ax.set_xlim(0, ticks)
    else:
        ax.set_xticks([class_cnt//2, class_cnt, class_cnt + class_cnt//2])
        ax.set_xlim(class_cnt//2, class_cnt + class_cnt//2)
    ax.set_yticks(byticks)
    ax.set_ylim(bylims)
    if log:
        ax.set_xscale('log')
        ax.set_xticks([1, 10, 100, 1000, 10000])
        ax.set_xlim(1, max_lim)
    # ax.set_yscale('log')
    # ax.minorticks_off()
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    ax.set_xlabel('$k$')
    #ax.set_ylabel(r'$ || P_k \hat f ||_2^2/ || \hat f ||_2^2$')
    ax.set_ylabel(r'$\hat{\Pi}(k)$')

    #eig
    ax =axs[2]
    #cumul_eig(ax, eigs, max_lim, class_cnt, log)
    just_eig(ax, eigs, int(class_cnt*100), class_cnt, True, alp, ticks=ticks, coloring=coloring)

    handles, labels = axs[0].get_legend_handles_labels()
    size = len(handles)//len(titles)
    #print(handles[0])
    #p = ax.plot([1,2],[3,4])
    #print(tuple(p)[0])
    #exit()
    new_handles = [tuple([handles[i+k*size] for k in range(len(titles))]) for i in range(size)]
    new_handles = [tuple(ax.plot([],[], ' '))[0]] + new_handles
    #leg=fig.legend(new_handles, labels, loc='lower right', ncol=len(tps[0])+1, frameon=True,
    #               columnspacing = 1, handlelength = 1, bbox_to_anchor = (0.05, 0.85, 0.55, 0.3))
    #print(new_handles)
    #exit()
    if coloring:
        ps = [ax.plot([0], [0], color=f'C{i}', linestyle='solid')[0] for i, tit in enumerate(titles)]
    else:
        ps = [ax.plot([0],[0], color='black', linestyle=style)[0] for _, style in zip(titles, linst)]
    #legend1 = plt.legend(ps, [title for title in titles], ncol=len(titles), loc=(-0.55,1.1))
    if d_lrs is not None:
        print(d_lrs)
        #legend1 = plt.legend(ps, [f'{title} ({str(acc[-1]*100)[:4]}%), ' + r'$D_{LR}=$' +f'[{exp_format(d_lr)}]' for title, acc, d_lr in zip(titles,accs, d_lrs)], ncol=len(titles), loc='lower center',
        #                     columnspacing=1, handlelength=1, bbox_to_anchor=(-2.0, 1.03, 2.0, 0.3))
        legend1 = plt.legend(ps, [f'{title} ({str(acc[-1] * 100)[:4]}%), ' + f'[{exp_format(d_lr)}]' for
                                  title, acc, d_lr in zip(titles, accs, d_lrs)], ncol=len(titles), loc='lower center',
                             columnspacing=1, handlelength=1, bbox_to_anchor=(-2.0, 1.03, 2.0, 0.3))
    else:
        legend1 = plt.legend(ps, [f'{title} ({str(acc[-1]*100)[:4]}%)' for title, acc in zip(titles,accs)], ncol=len(titles), loc='lower center',
                             columnspacing=1, handlelength=1, bbox_to_anchor=(-2.0, 1.03, 2.0, 0.3))
    fig.add_artist(legend1)
    #plt.gca().add_artist(legend1)

    fig.savefig(f'plot/{file_name}', dpi=300, bbox_inches='tight')
    plt.close(fig)

def just_eig(ax, eigs, max_lim, class_cnt, log, alp, ticks='full', coloring=True):
    linst = ['solid', 'dashed', 'dotted']
    for i, eig in enumerate(eigs):
        for name, v in eig.items():
            ax.errorbar(np.arange(v.shape[1])+1, np.mean(v,axis=0), np.std(v,axis=0), color=f'C{i}')
    ax.set_title(latex_transform('Eigenvalue',2, alp), y=-0.55)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height*0.85])
    ax.set_xlabel('$k$')
    #ax.set_xticks(list(np.arange(0, max_lim, max_lim // 4)) + [max_lim])
    if ticks == 'full':
        tot_cnt = len(v)
        ax.set_xticks([0, tot_cnt//2, tot_cnt, 4*tot_cnt//2 , 2*tot_cnt])
        ax.set_xlim(0, tot_cnt)
    elif ticks == 'zoom':
        ax.set_xticks([0, class_cnt//2, class_cnt, 4*class_cnt//2 , 2*class_cnt])
        ax.set_xlim(0, 2*class_cnt)
    elif ticks == 'sfh':
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        ax.set_xlim(0, 512)
        max_lim=1000+1
    else:
        ax.set_xticks([class_cnt//2, class_cnt, class_cnt + class_cnt//2])
        ax.set_xlim(class_cnt//2, class_cnt + class_cnt//2)
    ax.set_yscale('log')
    ax.minorticks_off()
    ax.set_ylim(1e-5,1e0)
    #max_lim=512
    if log:
        ax.set_xscale('log')
        ax.set_xticks([1, 10,100,1000,10000])
        ax.set_xlim(1,max_lim)
    if class_cnt is not None:
        ax.axvline(class_cnt, linestyle='dotted', color='black')
    ax.set_ylabel(r'$\rho_k/\rho_1$')

def cumul_eig(ax, eigs, max_lim, class_cnt, log):
    linst = ['solid', 'dashed', 'dotted']
    for i, eig in enumerate(eigs):
        for name, v in eig.items():
            v[0]=0
            x = name2plt[name].plot(ax, v/np.sum(v), cumulative=True, xlim=max_lim, linestyle=linst[i])
    ax.set_title(latex_transform('Cumul Eigenvalue',2), y=-0.55)
    box = ax.get_position()
    ax.set_position([box.x0, box.y0,
                     box.width, box.height*0.85])
    ax.set_xlabel('$k$')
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


def read_tps(titles, names, repeats, do_plot=True, xlim=512):
    dicts = []
    for title in titles:
        d = OrderedDict()
        for name in names:
            d[name] = []
            for repeat_name in repeats:
                d[name].append(np.load(f'{args.output}/examples/data/{repeat_name}{title}/{name}_tp.npy'))
                if len(d[name][-1]) > 4000:
                    d[name][-1] = d[name][-1][:4000]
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
    p_norms = []
    s_inits = []
    nc1s = []
    for title in titles:
        d = OrderedDict()
        norm_d = {}
        acc = []
        loss = []
        d_lr = []
        p_norm = []
        s_init = []
        nc1 = []
        for name in names:
            d[name] = []
            for repeat_name in repeats:
                d[name].append(np.load(f'{args.output}/examples/data/{repeat_name}{title}/{name}.npy'))
                if len(d[name][-1]) > 4000:
                    d[name][-1] = d[name][-1][:4000]
                with open(f'{args.output}/examples/data/{repeat_name}{title}/{name}.yaml', 'r') as stream:
                    yaml_dict = yaml.load(stream, yaml.SafeLoader)
                print(yaml_dict)
                acc.append(yaml_dict['acc']/100)
                loss.append(yaml_dict['loss'])
                d_lr.append(yaml_dict.get('d_lr'))
                p_norm.append(yaml_dict.get('p_norm'))
                s_init.append(yaml_dict.get('s_init'))
                nc1.append(yaml_dict.get('nc1'))
                norm_d[name] = float(yaml_dict['norm'])
            for i, arr in enumerate(d[name]):
                if len(arr) < xlim:
                    d[name][i] = np.concatenate([arr, np.zeros(xlim-len(arr))])
                d[name][i] = cumul(d[name][i])
            d[name] = np.stack(d[name])
        acc = np.array(acc)
        loss = np.array(loss)
        d_lr = np.array(d_lr)
        print(f'{title}', 'acc/loss/d_lr', np.std(acc), np.std(loss), np.std(d_lr))
        accs.append([trunc(np.mean(acc),3)])
        losses.append(trunc(np.mean(loss),4))
        d_lrs.append(np.mean(d_lr))
        p_norms.append(np.mean(p_norm))
        s_inits.append(np.mean(s_init))
        nc1s.append(np.mean(nc1))
        dicts.append(d)
        norm_dicts.append(norm_d)
    print('d_lr:', d_lrs)
    print('p_norm:', p_norms)
    print('s_init:', s_inits)
    print('nc1:', nc1s)
    return dicts, accs, d_lrs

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
                if len(d[name][-1]) > 4000:
                    d[name][-1] = d[name][-1][:4000]
            for i, arr in enumerate(d[name]):
                if len(arr) < xlim:
                    d[name][i] = np.concatenate([arr, np.zeros(xlim-len(arr))])
                d[name][i] /= d[name][i][0]
            d[name] = np.stack(d[name])
        dicts.append(d)

    return dicts

def single_run(file_name, titles, title_names, names, sp_names, repeats, class_cnt, ticks, log, coloring, alpha, xlim):
    d_tps = read_tps(titles, names, repeats, do_plot=False)
    d_sps, accs, d_lrs = read_sps(titles, sp_names, repeats, do_plot=False)
    d_eigs = read_eigs(titles, names, repeats, do_plot=False)
    #if file_name == 'fcn_mnist_illustrate2':
    #    d_lrs = None


    if file_name == 'resnet_cifar10_noise':
        aylims = [-0.05, 1.05]
        bylims = [0.0, 1.05]
        ayticks = [0.0, 0.25, 0.5, 0.75, 1.0]
        byticks = [0.0, 0.25, 0.5, 0.75, 1.0]

    elif ticks == 'short':
        aylims = [0.65, 1.05]
        bylims = [0.75, 1.05]
        ayticks = [0.7, 0.8, 0.9, 1.0]
        byticks = [0.8, 0.9, 1.0]
    else:
        aylims = [0.0, 1.05]
        bylims = [0.0, 1.05]
        ayticks = [0.0, 0.25, 0.5, 0.75, 1.0]
        byticks = [0.0, 0.25, 0.5, 0.75, 1.0]

    plot_all(file_name, d_tps, d_sps, accs, d_eigs, title_names, class_cnt, max_lim=512, log=log,
             aylims=aylims, bylims=bylims, ayticks=ayticks, byticks=byticks, ticks=ticks, d_lrs=d_lrs, coloring=coloring, alp=alpha)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.getcwd())
    parser.add_argument("-f", "--fignum", help="figure number", type=str, default='2bc')
    args = parser.parse_args()

    plot_dict = {
        '1':
            ['fig1',
             ['fig1_1', 'fig1_2'],
             ['full backprop', 'last layer only'],
             ['trained_last'],
             ['trained_last_dnn'],
             ['', '0', '1'],
             10,
             'full',
             True,
             True,
             False,
             ],
        '11':
            ['fig11',
             ['tab2_1','tab2_2' 'tab2_3'],
             [r'$\alpha=2\cdot10^{-1}$', r'$\alpha=2\cdot10^{0}$', r'$\alpha=2\cdot10^{1}$'],
             ['trained_last'],
             ['trained_last_dnn'],
             ['', '0', '1'],
             10,
             'full',
             True,
             True,
             False,
             ],
        '13':
            ['fig13',
             ['fig13_1', 'fig13_2', 'fig13_3'],
             ['no shuffle', '10% shuffle', 'random labels', ],
             ['trained_last'],
             ['trained_last_dnn'],
             ['', '0', '1'],
             10,
             'zoom',
             False,
             True,
             False,
             ],
        '3':
            ['fig3',
             ['fig3_1', 'fig3_2'],
             ['batchnorm', 'no batchnorm'],
             ['trained_last'],
             ['trained_last_dnn'],
             ['', '0', '1'],
             100,
             'zoom',
             False,
             True,
             False,
             ],
        '4':
            ['fig4',
             ['fig4_1', 'fig4_2', 'fig4_3'],
             ['lr=0.2', 'lr=0.05', 'lr=0.005'],
             ['trained_last'],
             ['trained_last_dnn'],
             ['', '0', '1'],
             100,
             'short',
             False,
             True,
             False,
             ],
    }



    xlim = 1024
    log = True
    #aylims = [0.0, 1.05]
    #bylims = [0.0, 1.05]
    #ayticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    #byticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    single_run(*plot_dict[args.fignum], xlim=xlim)