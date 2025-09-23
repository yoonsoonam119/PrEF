import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
from collections import OrderedDict
import yaml
import string

matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rc('font', **{'size':13})

def fit_log_lin(x,y):
    slope = (np.log(y[0])-np.log(y[-1]))/(np.log(x[-1])-np.log(x[0]))
    const = slope*np.log(x[-1]) + np.log(y[-1])
    print(const)
    return np.exp(const)*np.power(x,-slope), slope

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



def plot_all(loads, names):
    fig, axs = plt.subplots(1, 3, figsize=(10,2),gridspec_kw={'top':0.95, 'bottom': 0.15})
    plt.subplots_adjust(wspace=0.4)

    ax =axs[0]
    #ax.plot(data_cnts, test_accs)
    for i, (load, name) in enumerate(zip(loads,names)):
        if i == 2:
            continue
        data_cnts = load[0]
        ax.errorbar(data_cnts, load[1][0], load[1][1], label=name)
    #ax.set_title(latex_transform('Target Projection',0, alp=alp), y=-0.5)
    box = ax.get_position()
    #ax.set_position([box.x0, box.y0,
    #                 box.width, box.height * 0.85])
    ax.set_xticks([100,1000,10000])
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_ylim(5e-2, 1)
    ax.set_yticks([0.05, 0.1, 0.2, 0.8, 1])
    #ax.set_yscale('log')
    #ax.yaxis.set_tick_params(labelright=True, right=True)
    # ax.set_yscale('log')
    # ax.minorticks_off()
    #ax.set_xlabel('$\mathrm{data~cnt}$',fontdict={'size':15})
    ax.set_xlabel('$n$',fontdict={'size':15})
    #ax.set_ylabel(r'$ || P_k f^* ||_2^2/ || f^* ||_2^2$')
    ax.set_ylabel('$\mathrm{test~error}$', fontdict={'size':15})
    ax.set_title(latex_transform('Test error',0), y=-0.5, fontdict={'size':12})
    #ax.set_xscale('log')

    ax =axs[1]
    #ax.plot(data_cnts, test_losses)
    for i, load in enumerate(loads):
        if i == 2:
            continue
        data_cnts = load[0]
        ax.errorbar(data_cnts, load[2][0], load[2][1])
    #y_loss, slope = fit_log_lin(data_cnts[:10], test_losses[:10])
    #ax.plot(data_cnts[:10], y_loss, label=f'slope: {slope: .2e}')
    #y_loss, slope = fit_log_lin(data_cnts[10:], test_losses[10:])
    #ax.plot(data_cnts[10:], y_loss, label=f'slope: {slope: .2e}')
    #ax.set_title(latex_transform('Target Projection',0, alp=alp), y=-0.5)
    box = ax.get_position()
    #ax.set_position([box.x0, box.y0,
    #                 box.width, box.height * 0.85])
    ax.set_xticks([100,1000,10000])
    ax.set_xscale('log')
    ax.set_yscale('log')
    #ax.yaxis.set_tick_params(labelright=True, right=True)
    # ax.set_yscale('log')
    # ax.minorticks_off()
    #ax.set_xlabel('$\mathrm{data~cnt}$',fontdict={'size':15})
    ax.set_xlabel('$n$',fontdict={'size':15})
    #ax.set_ylabel(r'$ || P_k f^* ||_2^2/ || f^* ||_2^2$')
    ax.set_ylabel('$\mathrm{test~loss}$', fontdict={'size':15})
    ax.set_title(latex_transform('Test loss',1), y=-0.5, fontdict={'size':12})


    ax =axs[2]
    #ax.plot(data_cnts, d_lrs)
    for i, load in enumerate(loads):
        if i == 2 or i ==3:
            continue
        data_cnts = load[0]
        ax.errorbar(data_cnts, load[3][0], load[3][1])
    #ax.axhline(0.1, color='black', linestyle='dotted')
    #ax.set_title(latex_transform('Target Projection',0, alp=alp), y=-0.5)
    box = ax.get_position()
    #ax.set_position([box.x0, box.y0,
    #                 box.width, box.height * 0.85])
    ax.set_xticks([100,1000,10000])
    ax.set_xscale('log')
    ax.set_yscale('log')
    #ax.yaxis.set_tick_params(labelright=True, right=True)
    # ax.set_yscale('log')
    # ax.minorticks_off()
    #ax.set_xlabel('$\mathrm{data~cnt}$',fontdict={'size':15})
    ax.set_xlabel('$n$',fontdict={'size':15})
    #ax.set_ylabel(r'$ || P_k f^* ||_2^2/ || f^* ||_2^2$')
    ax.set_ylabel('$\mathcal{D}_{LR}$', fontdict={'size':15})
    ax.set_title(latex_transform('Richness measure',2), y=-0.5, fontdict={'size':12})


    fig.legend(bbox_to_anchor = (0.3, 0.9, 0.55, 0.3),ncols=4,handlelength=1)
    fig.savefig(f'plot/fig2', dpi=300, bbox_inches='tight')
    plt.close(fig)

def load(p):
    data_cnts = np.load(f'examples/data/{p}/data_cnts.npy')
    test_accs = np.load(f'examples/data/{p}/test_accs.npy')[:len(data_cnts)]
    test_losses = np.load(f'examples/data/{p}/test_losses.npy')[:len(data_cnts)]
    print(data_cnts)
    print(test_accs.shape)
    d_lrs = np.load(f'examples/data/{p}/d_lrs.npy')[:len(data_cnts)]
    test_accs_ = 1-0.01*np.mean(test_accs, axis=1)
    test_losses_ = np.mean(test_losses, axis=1)
    d_lrs_ = np.mean(d_lrs, axis=1)
    std_test_accs = 0.01*np.std(test_accs, axis=1)
    std_test_losses = np.std(test_losses, axis=1)
    std_d_lrs = np.std(d_lrs, axis=1)
    return [data_cnts, (test_accs_, std_test_accs), (test_losses_, std_test_losses), (d_lrs_, std_d_lrs)]

def load_gp():
    #GP data obtained from separate program
    data_cnts = np.array([122, 407, 1357, 4516, 15026, 30000, 45000])
    test_losses_ = np.array([1.0115045091667962, 0.8750439099425873, 0.7898995870862768, 0.6990034368341083, 0.6035350684966546, 0.5518136688324355, 0.5264760732519874])
    std_test_losses = np.zeros(7)
    test_accs_ = np.array([0.753, 0.635, 0.5409999999999999, 0.44899999999999995, 0.347, 0.30600000000000005, 0.28900000000000003])
    std_test_accs = np.zeros(7)
    d_lrs_ = np.ones(7)* 1.0
    std_d_lrs = np.zeros(7)
    return [[data_cnts, (test_accs_, std_test_accs), (test_losses_, std_test_losses), (d_lrs_, std_d_lrs)]]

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

    file_paths = ['fig2_1',
                  'fig2_2',
                  'fig2_1']
    names = ['data augmentation',
             'no data augmentation',
             'last-layer-only',
             'Gaussian Process']
    loads = [load(p) for p in file_paths]
    loads += load_gp()
    plot_all(loads, names)