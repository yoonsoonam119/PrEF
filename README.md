
# Disentangling Rich Dynamics from Feature Learning: A Framework for Independent Measurements
This repository is the official implementation of Disentangling Rich Dynamics from Feature Learning: A Framework for Independent Measurements.


# Requirements
You need Pytorch, Numpy, and PyYaml

# Overview:
Yamlfiles in ./yamls contain possible configurations(e.g. model, data, optimizer, lr) and ./models contain models. 
If you wish to add a different model or configuration, see README.md in both dirs.

# Run
## Figure 1
Use the following commands to reproduce Figure 1 in the main text.

1) To train a model and dump results (which will go to ./examples/data/fig1_{1,2}), 

        python train_and_dump_fig1.py --lazy {true,false}
   give different bools for --lazy to run both lazy and rich models.

3) To plot the results, use following command with yamlfile path 
   
        python plot.py --fignum 1
   This will create fig1.png in ./plot dir. You need to run both layz and rich model for the code to run.

## Figure 2a,2bc,3, and 6
Use the following commands to reproduce Figure 2,3, and 6 in the main text.

1) To train a model and dump results (which will go to ./examples/data/{yaml_name}), 

        python train_and_dump.py --yaml examples/yamls/{yaml_name}.yaml
   Give different yaml dirs for the experiments: fig2a, fig2bc_1, fig2bc_2, fig2bc_3, fig3_1, fig3_2, fig3_3, fig6_1, fig6_2.

2) To plot the results, use following command with yamlfile path
   
        python plot.py --fignum {fignum}
   Give the fignum (2bc, 3, 6) in fignum. This will create fig{fignum}.png in ./plot dir. You need to run all sub experiments (e.g. fig3_1, fig3_2, fig3_3 for fignum =3)

## Figure 4 
Use the following commands to reproduce Figure 4 in the main text.

1) To train a model and dump results (which will go to ./examples/data/fig4), 

        python train_and_dump_fig4_7.py --yaml exmaples/yaml/fig4.yaml 

2) To plot the results, use following command with yamlfile path
   
        python plot_fig4.py
        This will create fig4.png in ./plot dir.
   
## Figure 5 
Use the following commands to reproduce Figure 4 in the main text.

1) To train a model and dump results (which will go to ./examples/data/fig5_{1,2}), 

        python train_and_dump_fig5.py --yaml exmaples/yaml/fig5_{1,2}.yaml 
Run both fig5_1 (augmentation) and fig5_2 (no augmentation)

2) To plot the results, use following command with yamlfile path
   
        python plot_fig5.py
        This will create fig5.png in ./plot dir.
   
## Figure 7 
Use the following commands to reproduce Figure 4 in the main text.

1) To train a model and dump results (which will go to ./examples/data/fig7), 

        python train_and_dump_fig4_7.py --yaml exmaples/yaml/fig7.yaml 

2) To plot the results, use following command with yamlfile path
   
        python plot_fig7.py
        This will create fig7.png in ./plot dir.
