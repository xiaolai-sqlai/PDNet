from __future__ import absolute_import

import copy
import torch
from torch import nn
from torch.nn import init
from .layer import BatchDrop, BatchErasing

from .pdnet import PDNet


class GlobalAvgPool2d(nn.Module):
    def __init__(self, p=1):
        super(GlobalAvgPool2d, self).__init__()
        self.p = p
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        out = x.pow(self.p)
        out = self.gap(out)
        return out.pow(1/self.p)


class GlobalMaxPool2d(nn.Module):
    def __init__(self, p=1):
        super(GlobalMaxPool2d, self).__init__()
        self.p = p
        self.gap = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        out = x.pow(self.p)
        out = self.gap(out)
        return out.pow(1/self.p)


class DBN(nn.Module):
    def __init__(self, num_classes=751, net="d-32-64-128-256_l-2-3-7-2_m-3.0", num_parts=[1,2], feat_num=0, std=0.1, drop_path=0.0, drop=0.0, erasing=0.0):
        super(DBN, self).__init__()
        self.num_parts = num_parts
        if self.training:
            self.batch_erasing = nn.Identity()
            if drop > 0:
                self.batch_erasing = BatchDrop(drop=drop)
            elif erasing > 0:
                self.batch_erasing = BatchErasing(smax=erasing)

        dims, layers, mlp_ratio = net.split("_")
        dims = [int(l) for l in dims.split("-")[1:]]
        layers = [int(l) for l in layers.split("-")[1:]]
        mlp_ratio = float(mlp_ratio.split("-")[1])

        model = PDNet(dims=dims, layers=layers, mlp_ratio=mlp_ratio, act_type="relu", drop_path_rate=drop_path)
        in_num = 1024

        old_checkpoint = torch.load("pretrain/{}.pth".format(net), "cpu")
        new_checkpoint = dict()
        for key in old_checkpoint.keys():
            if key.startswith("module."):
                new_checkpoint[key[7:]] = old_checkpoint[key]
            else:
                new_checkpoint[key] = old_checkpoint[key]
        model.load_state_dict(new_checkpoint)

        self.feature = nn.Sequential(
            model.first_conv,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4[:-1]
        )
        
        self.branch_1 = nn.Sequential(
            model.layer4[-1],
            model.head
        )
        self.branch_2 = copy.deepcopy(self.branch_1)

        self.pool_list = nn.ModuleList()
        self.feat_list = nn.ModuleList()
        self.bn_list = nn.ModuleList()
        self.class_list = nn.ModuleList()

        for i in range(len(self.num_parts)):
            self.pool_list.append(GlobalAvgPool2d(p=2))
            if feat_num == 0:
                feat = nn.Identity()
                bn_num = in_num
            else:
                feat = nn.Linear(in_num, feat_num, bias=False)
                init.kaiming_normal_(feat.weight)
                bn_num = feat_num
            self.feat_list.append(feat)
            bn = nn.BatchNorm1d(bn_num)
            init.normal_(bn.weight, mean=1.0, std=std)
            init.normal_(bn.bias, mean=0.0, std=std)
            self.bn_list.append(bn)

            linear = nn.Linear(bn_num, num_classes, bias=False)
            init.normal_(linear.weight, std=0.001)
            self.class_list.append(linear)


        for i in range(sum(self.num_parts)):
            self.pool_list.append(GlobalMaxPool2d(p=1))
            feat = nn.Identity()
            if feat_num == 0:
                feat = nn.Identity()
                bn_num = in_num
            else:
                feat = nn.Linear(in_num, feat_num, bias=False)
                init.kaiming_normal_(feat.weight)
                bn_num = feat_num
            self.feat_list.append(feat)
            bn = nn.BatchNorm1d(bn_num)
            init.normal_(bn.weight, mean=1.0, std=std)
            init.normal_(bn.bias, mean=0.0, std=std)
            bn.bias.requires_grad = False
            self.bn_list.append(bn)

            linear = nn.Linear(bn_num, num_classes, bias=False)
            init.normal_(linear.weight, std=0.001)
            self.class_list.append(linear)
        
        self.feat_num = bn_num


    def forward(self, x):
        if self.training:
            x = self.batch_erasing(x)
        x = self.feature(x)
        x1 = self.branch_1(x)
        x2 = self.branch_2(x)

        x_chunk = [x1, x2, x1] + list(torch.chunk(x2, dim=2, chunks=self.num_parts[1]))
        pool_list = []
        feat_list = []
        bn_list = []
        class_list = []

        for i in range(len(self.num_parts)+sum(self.num_parts)):
            pool = self.pool_list[i](x_chunk[i]).flatten(1)
            pool_list.append(pool)
            feat = self.feat_list[i](pool)
            feat_list.append(feat)
            bn = self.bn_list[i](feat)
            bn_list.append(bn)
            feat_class = self.class_list[i](bn)
            class_list.append(feat_class)

        if self.training:
            return class_list, bn_list[:2]
        return bn_list,


