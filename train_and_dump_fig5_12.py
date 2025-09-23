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

def dump_epoch(model, train_loader, test_loader, train_info, epoch, path, init_kernel = None):

    save_name = str(epoch) + '_last'
    pref = get_pref(model, train_loader, -1)
    true_projection, self_projections, d_lr, out_norm = pref.project(test_loader, device)
    eig = np.power(pref.s, 2)
    d = {'name': '',
         'acc': train_info['te_acc'],
         'loss': train_info['te_loss'],
         'norm': out_norm.item(),
         'd_lr': d_lr.item(),
         'nc1': pref.nc1,
         'sigma_w': pref.sigma_w,
         'p_norm': pref.p_norm,
         's_init': pref.get_s_init(init_kernel)
         }
    print(d)
    init_kernel = pref.kernel
    dump(true_projection, self_projections, eig, d, path, save_name)

    return init_kernel

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", help="outputpath", type=str, default=os.path.join(os.getcwd(),'examples'))
    #parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='examples/fig2bc_1.yaml', required=True)
    parser.add_argument("-y", "--yamlpath", help="yamlfile", type=str, default='examples/yamls/fig5.yaml')
    parser.add_argument("-l", "--loadpath", help="loadfile", type=str, default=None)
    parser.add_argument("-r", "--repeats", help="loadfile", type=int, default=3)
    args = parser.parse_args()

    repeats = [''] + [str(x) for x in range(args.repeats -1)]
    yamlreader = YamlReader(args)



    epoch_d = {'fig12': [0,200,3000], 'fig5': [0,1,5,30,400]}
    figure_name = args.yamlpath.split('/')[-1][:-5]
    assert figure_name in epoch_d
    epoch_list = epoch_d[figure_name]

    for repeat_str in repeats:
        dir_path = 'examples/data/' + repeat_str + figure_name
        dir = os.makedirs(dir_path, exist_ok=True)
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
        init_kernel = dump_epoch(model, train_loader, test_loader, train_info, 'init', path=dir_path)
        final_epochs = loop_kwargs['epochs']

        for i in range(len(epoch_list)-1):
            loop_kwargs['epochs'] = epoch_list[i+1] - epoch_list[i]
            report = train_loop(model, train_loader, test_loader, optimizer,
                                                      saver=saver, save_epochs=epoch_list,**loop_kwargs)
            train_info = {'run_idx': 0, 'epochs': final_epochs, 'tr_acc': report[-1][0], 'te_acc': report[-1][1],
                        'tr_loss': report[-1][2],'te_loss': report[-1][3]}

            model = model.to('cpu')
            dump_epoch(model, train_loader, test_loader, train_info, epoch_list[i+1], path=dir_path, init_kernel=init_kernel)
            model = model.to(device)
        saver.save(model, device, train_info, the_base=False, name='trained')