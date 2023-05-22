📋 A template README.md for code accompanying a Machine Learning paper

# PrEF: Defining and Visualising Feature Learning in Deep Neural Networks by Diagonalizing the Forward Feature Map
This repository is the official implementation of PrEF: Defining and Visualising Feature Learning in Deep Neural Networks by Diagonalizing the Forward Feature Map.


# Requirements
You need Pytorch and Numpy

# Overview:
Yamlfiles in ./yamls contain possible configurations(e.g. model, data, optimizer, lr) and ./models contain models. 
If you wish to add a different model or configuration, see README.md in both dirs.

# Run
## Figure 2
Use the following commands to reproduce Figure 2 in the main text.

1) To train a model with a particular set up, use -y option and yamlfile 

        python 01_train_model.py -y yamls/wideresnet_cifar10_mse_10c_full_bestsgd

2) To dump the PrEF results, use -y option on the same yamlfile after training

        python 02_dump_pref.py -y yamls/wideresnet_cifar10_mse_10c_full_bestsgd

3) To plot the results for the full forward feature map, use following command with yamlfile path 
   
        python 03_plot_last_by_epoch.py -y yamls/wideresnet_cifar10_mse_10c_full_bestsgd

![image](https://github.com/yoonsoonam119/PrEF/assets/72937398/63934085-5a32-4701-8aae-5716e660244b)
The result will be in the ./plots dir with the name of the yamlfile. The process can be applied to any set up in ./yamls

## Figure 4
To reproduce Figure 4, and observe the layerwise alignment, use following commands

1) Again, train the particular set up. This process can be ignored if you've already trained a model and "trained.data" exists in corresponding dir in ./data

        python 01_train_model.py -y yamls/wideresnet_cifar10_mse_10c_full_bestsgd

2) To dump the PrEF results, use -y option and use **-l True** option and **-n 1000** and **-t 1** option.
"-l" option invokes layerwise forward feature map, while "-n" assigns the number of datapoints to calculate PrEF. 
   Because intermediate layers can be large, use of "-l" without suitable "-n" may cause out of memory error (e.g. 150GB). 
   The experiments in the text were conducted with n > 10000. Finally "-t 1" option requires the dump on "trained.data" only.

        python 02_dump_pref.py -l True -n 1000 -t 1 -y yamls/wideresnet_cifar10_mse_10c_full_bestsgd

3) To plot, use following command with yamlfile path

        python 03_plot_layerwise.py -y yamls/wideresnet_cifar10_mse_10c_full_bestsgd 

![image](https://github.com/yoonsoonam119/PrEF/assets/72937398/24b7ab9e-25da-40c0-bfa5-0066c9b8c95b)
The result will be in the ./plots dir with the name of the yamlfile. The process can be applied to any set up in ./yamls

📋 Optional: include a graphic explaining your approach/main result, bibtex entry, link to demos, blog posts and tutorials
.

pip install -r requirements.txt
📋 Describe how to set up the environment, e.g. pip/conda/docker commands, download datasets, etc...

Training
To train the model(s) in the paper, run this command:

python train.py --input-data <path_to_data> --alpha 10 --beta 20
📋 Describe how to train the models, with example commands on how to train the models in your paper, including the full training procedure and appropriate hyperparameters.

Evaluation
To evaluate my model on ImageNet, run:

python eval.py --model-file mymodel.pth --benchmark imagenet
📋 Describe how to evaluate the trained models on benchmarks reported in the paper, give commands that produce the results (section below).

Pre-trained Models
You can download pretrained models here:

My awesome model trained on ImageNet using parameters x,y,z.
📋 Give a link to where/how the pretrained models can be downloaded and how they were trained (if applicable). Alternatively you can have an additional column in your results table with a link to the models.

Results
Our model achieves the following performance on :

Image Classification on ImageNet
Model name	Top 1 Accuracy	Top 5 Accuracy
My awesome model	85%	95%
📋 Include a table of results from your paper, and link back to the leaderboard for clarity and context. If your main result is a figure, include that figure and link to the command or notebook to reproduce it.

Contributing
📋 Pick a licence and describe how to contribute to your code repository.
