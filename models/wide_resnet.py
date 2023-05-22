import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.autograd import Variable


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, bn=nn.BatchNorm2d, skip=True):
        super(BasicBlock, self).__init__()
        self.skip = skip
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = bn(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = bn(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                bn(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.skip:
            #print('basic', self.shortcut)
            out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, bn=nn.BatchNorm2d, skip=True):
        super(Bottleneck, self).__init__()
        self.skip=skip
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = bn(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = bn(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion*planes, kernel_size=1, bias=False)
        self.bn3 = bn(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                bn(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.skip:
            #print('bottleneck', self.shortcut)
            out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, pretrained=False, batch_norm=True, skip1=True, skip2=True, skip3=True, skip4=True):
        super(ResNet, self).__init__()
        self.in_planes = 64
        self.p_mat = None
        if batch_norm:
            self.bn = nn.BatchNorm2d
        else:
            self.bn = nn.Identity

        self.conv1 = conv3x3(3,64)
        self.bn1 = self.bn(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1, bn=self.bn, skip=skip1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2, bn=self.bn, skip=skip2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2, bn=self.bn, skip=skip3)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2, bn=self.bn, skip=skip4)
        self.linear = nn.Linear(512*block.expansion, num_classes)

        if pretrained:
            state_dict = torch.hub.load('pytorch/vision:v0.10.0', 'wide_resnet18', pretrained=True).state_dict()
            print(state_dict)
            self.load_state_dict(state_dict)

    def _make_layer(self, block, planes, num_blocks, stride, bn=nn.BatchNorm2d, skip=True):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride, bn, skip))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def register_p_mat(self, mat):
        del self.p_mat
        self.register_buffer('p_mat', mat)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        if self.p_mat is not None:
            out = torch.matmul(out,self.p_mat)
        out = self.linear(out)
        return out

    def except_last(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        return out

    def until_layer(self, x, idx=-1):
        if idx == 0:
            return x.view(x.size(0),-1)
        out = F.relu(self.bn1(self.conv1(x)))
        for i, layer in enumerate([self.layer1, self.layer2, self.layer3]):
            out = layer(out)
            if i+1 == idx:
                out = out.view(out.size(0),-1)
                return out
        if idx in (-1, 4):
            out = self.layer4(out)
            out = F.avg_pool2d(out, 4)
            out = out.view(out.size(0), -1)
            return out
        assert 0

    def get_layer(self, idx):
        if idx == 0:
            return nn.ModuleList([self.conv1, self.layer1])
        else:
            layers = [self.layer2, self.layer3, self.layer4, self.linear]
            return layers[idx-1]

    def get_layer_cnt(self):
        #because the last layer cnts as one.
        return 5

    def last(self):
        return self.linear

    def reinit_last(self, num_classes=None):
        width = self.linear.weight.size()[1]
        if num_classes is not None:
            self.linear = nn.Linear(width, num_classes)
        else:
            k = 1 / np.sqrt(width)
            nn.init.uniform_(self.linear.weight, -k,k)
            nn.init.uniform_(self.linear.bias, -k,k)

def ResNet18(num_classes=10, pretrained=False, batch_norm=True, skip1=True, skip2=True, skip3=True, skip4=True):
    return ResNet(BasicBlock, [2,2,2,2], num_classes, pretrained=pretrained, batch_norm=batch_norm, skip1=skip1, skip2=skip2, skip3=skip3, skip4=skip4)

def ResNet34(num_classes=10):
    return ResNet(BasicBlock, [3,4,6,3], num_classes)

def ResNet50(num_classes=10, pretrained=False, batch_norm=True, skip1=True, skip2=True, skip3=True, skip4=True):
    return ResNet(BasicBlock, [3,4,6,3], num_classes, pretrained=pretrained, batch_norm=batch_norm, skip1=skip1, skip2=skip2, skip3=skip3, skip4=skip4)

def ResNet101(num_classes=10):
    return ResNet(Bottleneck, [3,4,23,3], num_classes)

def ResNet152(num_classes=10):
    return ResNet(Bottleneck, [3,8,36,3], num_classes)

def test_resnet():
    net = ResNet50()
    y = net(Variable(torch.randn(1,3,32,32)))
    print(y.size())

# test_resnet()
if __name__ == '__main__':
    #model = ResNet18(batch_norm=True, skip1=False, skip2=False, skip3=False, skip4=False)
    model = ResNet18(batch_norm=True, num_classes=10)
    print(model)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(total_params)
    #exit()
    data = torch.ones(1, 3, 32, 32)
    #model(data)
    for i in range(0, 5):
        #model.until_layer(data, 4)
        print(i, model.until_layer(data, i).size())