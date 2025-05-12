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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--repeats", help="repeats", type=int, default=2)
    args = parser.parse_args()

    print(os.getcwd())
    name_path_dict = {'11':'../examples/data/temp', '22': '../examples/data/temp'}
    module_name = 'fc'
    plot_from_alignment_dump(name_path_dict, module_name, plot_path='../')