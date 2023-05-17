This is where you define your models.

Remember to add three functions for your nn.Module

until_layer(self, x, layer_idx):-> Tensor

get_layer(self, x, layer_idx):-> nn.Module

get_layer_cnt(self):-> int

    def until_layer(self, x, layer_idx=-1):
        if layer_idx == 0:
            return torch.flatten(x,1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        for idx, layer in enumerate([self.layer1, self.layer2, self.layer3]):
            x = layer(x)
            if idx+1 == layer_idx:
                return torch.flatten(x,1)

        if layer_idx in (-1, 4):
            x = self.layer4(x)
            x = self.avgpool(x)
            return torch.flatten(x,1)

        assert 0

    def get_layer(self, idx):
        if idx == 0:
            return nn.ModuleList([self.conv1, self.layer1])
        else:
            layers = [self.layer2, self.layer3, self.layer4]
            return layers[idx-1]

    def get_layer_cnt(self):
        #because the last layer cnts as one.
        return 5