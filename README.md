
# Decoupling Dynamical Richness from Representation Learning: Towards Practical Measurement
This repository is the official implementation of Decoupling Dynamical Richness from Representation Learning: Towards Practical Measurement.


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

## Table 2 (Figure 11) and Figures 3 and 4
Use the following commands to reproduce Table 1, Table 2 (Figure 11), Figure 3, and Figure 4 in the main text.

1) To train a model and dump results (which will go to ./examples/data/{yaml_name}), 

        python train_and_dump.py --yaml examples/yamls/{yaml_name}.yaml
   Give different yaml dirs for the experiments: tab1, tab2_1, tab2_2, tab2_3, fig3_1, fig3_2, fig4_1, fig4_2, fig4_3.

2) To plot the results, use following command with yamlfile path
   
        python plot.py --fignum {fignum}
   Give the fignum (11, 3, 4) in fignum. This will create fig{fignum}.png in ./plot dir. You need to run all sub experiments (e.g. fig3_1 and fig3_2 for fignum =3)

## Figure 2 
Use the following commands to reproduce Figure 2 in the main text.

1) To train a model and dump results (which will go to ./examples/data/fig2_{1,2}), 

        python train_and_dump_fig2.py --yaml exmaples/yaml/fig2_{1,2}.yaml 
Run both fig2_1 (augmentation) and fig2_2 (no augmentation)

2) To plot the results, use following command with yamlfile path
   
        python plot_fig2.py
        This will create fig2.png in ./plot dir.

## Figure 5 
Use the following commands to reproduce Figure 5 in the main text.

1) To train a model and dump results (which will go to ./examples/data/fig5), 

        python train_and_dump_fig5_12.py --yaml exmaples/yaml/fig5.yaml 

2) To plot the results, use following command with yamlfile path
   
        python plot_fig5.py
        This will create fig5.png in ./plot dir.

## Figure 12 
Use the following commands to reproduce Figure 12 in the main text.

1) To train a model and dump results (which will go to ./examples/data/fig12), 

        python train_and_dump_fig5.py --yaml exmaples/yaml/fig12.yaml 

2) To plot the results, use following command with yamlfile path
   
        python plot_fig12.py
        This will create fig12.png in ./plot dir.
   

   

