from functools import partial
from typing import Any, cast, Dict, List, Optional, Union

import torch
import torch.nn as nn

__all__ = [
    "VGG",
    "vgg11",
    "vgg11_bn",
    "vgg13",
    "vgg13_bn",
    "vgg16",
    "vgg16_bn",
    "vgg19",
    "vgg19_bn",
]


class VGG(nn.Module):
    def __init__(
        self, features: nn.Module, num_classes: int = 1000, init_weights: bool = True, dropout: float = 0.5, do_dropout = True,
    ) -> None:
        super().__init__()

        if do_dropout:
            self.dropout = nn.Dropout
        else:
            self.dropout = nn.Identity

        self.features = features
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            self.dropout(p=dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            self.dropout(p=dropout),
            nn.Linear(4096, num_classes),
        )
        if init_weights:
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, 0.01)
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def until_layer(self, x: torch.Tensor, layer_idx=-1) -> torch.Tensor:
        if len(self.features) == 31:
            idx2layer = [0, 5, 10, 17, 24, 31, 31]
        elif len(self.features) == 44:
            idx2layer = [0, 7, 14, 24, 34, 44, 44]
        else:
            print(len(self.features))
            print(self.features)
            assert 0
        x = self.features[:idx2layer[layer_idx]](x)
        if layer_idx == -1 or layer_idx == 6:
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.classifier[:-1](x)
        x = torch.flatten(x, 1)
        #print(x.size())
        return x

    def get_layer_cnt(self):
        #because the last layer cnts as one.
        return 7

    def except_last(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier[:-1](x)
        return x

    def last(self):
        return self.classifier[-1]


def make_layers(cfg: List[Union[str, int]], batch_norm: bool = False, min_batch=-1) -> nn.Sequential:
    layers: List[nn.Module] = []
    in_channels = 3
    for i, v in enumerate(cfg):
        if v == "M":
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            v = cast(int, v)
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm and i >= min_batch:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)


cfgs: Dict[str, List[Union[str, int]]] = {
    "A": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "B": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "D": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
    "E": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
}


def _vgg(cfg: str, batch_norm: bool, weights, progress: bool, do_dropout, min_batch, **kwargs: Any) -> VGG:

    model = VGG(make_layers(cfgs[cfg], batch_norm=batch_norm, min_batch=min_batch), do_dropout=do_dropout, **kwargs)
    if weights is not None:
        model.load_state_dict(weights.get_state_dict(progress=progress))
    return model


def vgg11(*, batch_norm=True, weights = None, progress: bool = True, do_dropout=True, min_batch=-1, **kwargs: Any) -> VGG:
    return _vgg("A", batch_norm, weights, progress, do_dropout=do_dropout, min_batch=min_batch,  **kwargs)

def vgg13(*, batch_norm=True, weights = None, progress: bool = True, do_dropout=True, min_batch=-1, **kwargs: Any) -> VGG:
    return _vgg("B", batch_norm, weights, progress, do_dropout=do_dropout, min_batch=min_batch,  **kwargs)

def vgg16(*, batch_norm=True, weights = None, progress: bool = True, do_dropout=True, min_batch=-1,  **kwargs: Any) -> VGG:
    return _vgg("D", batch_norm, weights, progress, do_dropout=do_dropout, min_batch=min_batch,  **kwargs)

def vgg19(*, batch_norm=True, weights = None, progress: bool = True, do_dropout=True, min_batch=-1,  **kwargs: Any) -> VGG:
    return _vgg("E", batch_norm, weights, progress, do_dropout=do_dropout, min_batch=min_batch,  **kwargs)


if __name__ == '__main__':
    model = vgg16(num_classes=10, do_dropout=False, batch_norm=True, min_batch=0)
    data = torch.randn(1,3,32,32,)
    print(model)
    #exit()
    for i in range(model.get_layer_cnt()):
        print(i, model.until_layer(data, i).size())
    #print(model)