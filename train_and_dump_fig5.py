import numpy as np
import torch
from src import train_loop
from src import YamlReader
import os, time
import argparse
import yaml
from src import PrEF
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

def get_d_lr(model, train_loader, test_loader):
    pref = get_pref(model, train_loader, -1)
    true_projection, self_projections, d_lr, out_norm = pref.project(test_loader, device)
    return d_lr

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.path.join(os.getcwd(),'examples'))
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='examples/fig2bc_1.yaml', required=True)
    parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='examples/yamls/fig5_1.yaml')
    parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default=None)
    parser.add_argument("-r", "--repeats", help="loadfile", type=int, default=3)
    args = parser.parse_args()

    repeats = [''] + [str(x) for x in range(args.repeats -1)]
    data_cnts = np.array(
        [100, 200, 300, 400, 600, 700, 800, 900, 1000, 2000, 3000, 4000, 6000, 7000, 8000, 9000, 10000, 20000, 50000])
    data_cnts = [2,4]
    yamlreader = YamlReader(args)
    accs = {}
    losses = {}
    d_lrs = {}

    for data_cnt in data_cnts:
        for repeat_str in repeats:
            print(args.yamlpath)
            saver = yamlreader.get_saver(0)

            model = yamlreader.get_model('cpu')
            if args.loadpath is not None:
                print('!!!!LOADING!!!!!')
                print(args.loadpath)
                state_dict = yamlreader.load_state_dict(args.loadpath)
                model.load_state_dict(state_dict)

            optimizer = yamlreader.get_opt(model)
            train_loader, test_loader = yamlreader.get_loaders()
            loop_kwargs = yamlreader.get_loop_kwargs()
            train_info = {'run_idx': 0, 'epochs': 0, 'tr_acc': 0.0, 'te_acc': 0.0, 'tr_loss': 0.0,
                          'te_loss': 0.0}
            saver.save(model, device, train_info, the_base=False, name='init')
            yamlreader.dump()
            final_epochs = loop_kwargs['epochs']

            report = train_loop(model, train_loader, test_loader, optimizer, **loop_kwargs)
            train_info = {'run_idx': 0, 'epochs': final_epochs, 'tr_acc': report[-1][0], 'te_acc': report[-1][1],
                          'tr_loss': report[-1][2],'te_loss': report[-1][3]}
            d_lr = get_d_lr(model, train_loader, test_loader)
            del train_loader
            del test_loader
            del model
        if data_cnt not in accs:
            accs[data_cnt] = []
        if data_cnt not in losses:
            losses[data_cnt] = []
        if data_cnt not in d_lrs:
            d_lrs[data_cnt] = []
        accs[data_cnt].append(report[-1][1])
        losses[data_cnt].append(report[-1][3])
        d_lrs[data_cnt].append(d_lr)

    fig_name = args.yamlpath.split('/')[-1][:-5]
    os.makedirs(f'{args.output}/data/{fig_name}', exist_ok=True)
    np.save(f'{args.output}/data/{fig_name}/data_cnts', data_cnts)
    accs_arr = []
    losses_arr = []
    d_lrs_arr = []
    for data_cnt in data_cnts:
        accs_arr.append(np.array(accs[data_cnt]))
        losses_arr.append(np.array(losses[data_cnt]))
        d_lrs_arr.append(np.array(d_lrs[data_cnt]))
    accs_arr = np.stack(accs_arr)
    losses_arr = np.stack(losses_arr)
    d_lrs_arr = np.stack(d_lrs)
    np.save(f'{args.output}/data/{fig_name}/test_accs', accs_arr)
    np.save(f'{args.output}/data/{fig_name}/test_losses', losses_arr)
    np.save(f'{args.output}/data/{fig_name}/d_lrs', d_lrs_arr)