This is the default location for your dataset, where the dataset will be downloaded.
If you already have datasets, please change the "datapath" option in the yaml file.

e.g. in the template.yaml change from


    train_dataset:
        datatype: 'Cifar10'
        data_cnt: -1
        batch_size: 128
        train: True
        augment: True
        shuffle: True
        flatten: False

to 

    train_dataset:
        datatype: 'Cifar10'
        datapath: '/path/to/dataset/'
        data_cnt: -1
        batch_size: 128
        train: True
        augment: True
        shuffle: True
        flatten: False

for both train_dataset and test_dataset