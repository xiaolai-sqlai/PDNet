
import torch
import torch.nn as nn


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob,3):0.3f}'

class MlpHead(nn.Module):
    def __init__(self, dim, num_classes=1000, mlp_ratio=4, act_type="relu", drop_rate=0.2):
        super().__init__()
        hidden_features = min(2048, int(mlp_ratio * dim))
        self.fc1 = nn.Linear(dim, hidden_features, bias=False)
        self.norm = nn.BatchNorm1d(hidden_features)
        self.act = Act(hidden_features, act_type)
        self.drop = nn.Dropout(drop_rate)
        self.fc2 = nn.Linear(hidden_features, num_classes, bias=False)

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


class Act(nn.Module):
    def __init__(self, out_planes=None, act_type="relu", inplace=True):
        super(Act, self).__init__()

        self.act = None
        if act_type == "relu":
            self.act = nn.ReLU(inplace=inplace)
        elif act_type == "prelu":
            self.act = nn.PReLU(out_planes)
        elif act_type == "hardswish":
            self.act = nn.Hardswish(inplace=True)
        elif act_type == "silu":
            self.act = nn.SiLU(inplace=True)
        elif act_type == "gelu":
            self.act = nn.GELU()

    def forward(self, x):
        if self.act is not None:
            x = self.act(x)
        return x


class ConvX(nn.Module):
    def __init__(self, in_planes, out_planes, groups=1, kernel_size=3, stride=1, padding=None, act_type="gelu"):
        super(ConvX, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, groups=groups, padding=kernel_size//2 if padding is None else padding, bias=False)
        self.norm = nn.BatchNorm2d(out_planes)
        self.act = Act(out_planes, act_type)

    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        out = self.act(out)
        return out


class LearnablePool2d(nn.Module):
    def __init__(self, dim, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.dim = dim
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.Tensor(1, 1, kernel_size, kernel_size), requires_grad=True)
        nn.init.normal_(self.weight, 0, 0.01)
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x):
        weight = self.weight.repeat(self.dim, 1, 1, 1)
        out = nn.functional.conv2d(x, weight, None, self.stride, self.padding, groups=self.dim)
        return self.norm(out)


class ChannelLearnablePool2d(nn.Module):
    def __init__(self, dim, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=stride, groups=dim, padding=padding, bias=False)
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x):
        out = self.conv(x)
        return self.norm(out)


class CNNBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1, act_type="gelu", mlp_ratio=1.0, global_pool="avg", local_pool="channel-3", group_width=4, drop_path=0.0):
        super(CNNBlock, self).__init__()
        mid_planes = int(out_planes*mlp_ratio)

        self.proj_in = ConvX(in_planes, mid_planes, groups=1, kernel_size=1, stride=stride, act_type=act_type)
        self.proj_dw = ConvX(mid_planes, mid_planes, groups=mid_planes//group_width, kernel_size=3, stride=1, act_type=None)

        self.l_pool = None
        if local_pool is not None:
            kernel_size = int(local_pool.split("-")[1])
            if local_pool.startswith("avg"):
                self.l_pool = nn.AvgPool2d(kernel_size, stride=1, padding=kernel_size//2)
            elif local_pool.startswith("max"):
                self.l_pool = nn.MaxPool2d(kernel_size, stride=1, padding=kernel_size//2)
            elif local_pool.startswith("learnable"):
                self.l_pool = LearnablePool2d(mid_planes, kernel_size, stride=1, padding=kernel_size//2)
            elif local_pool.startswith("channel"):
                self.l_pool = ChannelLearnablePool2d(mid_planes, kernel_size, stride=1, padding=kernel_size//2)

        self.g_pool = None
        if global_pool == "avg":
            self.g_pool = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Sigmoid()
            )
        elif global_pool == "max":
            self.g_pool = nn.Sequential(
                nn.AdaptiveMaxPool2d(1),
                nn.Sigmoid()
            )
        self.proj_out = ConvX(mid_planes, out_planes, groups=1, kernel_size=1, stride=1, act_type=None)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        out = self.proj_in(x)
        out = self.proj_dw(out)
        if self.l_pool is not None and self.g_pool is not None:
            out = (self.l_pool(out) + out) * self.g_pool(out)
        elif self.l_pool is None and self.g_pool is not None:
            out = out * self.g_pool(out)
        elif self.l_pool is not None and self.g_pool is None:
            out = self.l_pool(out) + out
        out = self.proj_out(out)
        x = self.drop_path(out) + x
        return x


class DownBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride=2, act_type="gelu", mlp_ratio=1.0, drop_path=0.0):
        super(DownBlock, self).__init__()
        mid_planes = int(out_planes*mlp_ratio)

        self.mlp = nn.Sequential(
            ConvX(in_planes, mid_planes, groups=1, kernel_size=1, stride=1, act_type=act_type),
            ConvX(mid_planes, mid_planes, groups=mid_planes//4, kernel_size=3, stride=stride, act_type=act_type),
            ConvX(mid_planes, out_planes, groups=1, kernel_size=1, stride=1, act_type=None)
        )

        self.skip = nn.Sequential(
            ConvX(in_planes, in_planes, groups=in_planes//4, kernel_size=3, stride=2, act_type=None),
            ConvX(in_planes, out_planes, groups=1, kernel_size=1, stride=1, act_type=None)
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        x = self.drop_path(self.mlp(x)) + self.skip(x)
        return x


class PDNet(nn.Module):
    # pylint: disable=unused-variable
    def __init__(self, dims, layers, act_type="gelu", mlp_ratio=1.0, global_pool="avg", local_pool="channel-3", group_width=4, drop_path_rate=0., num_classes=1000):
        super(PDNet, self).__init__()
        self.global_pool = global_pool
        self.local_pool = local_pool
        self.act_type = act_type
        self.mlp_ratio = mlp_ratio
        self.group_width = group_width
        self.drop_path_rate = drop_path_rate

        if isinstance(dims, int):
            dims = [dims//2, dims, dims*2, dims*4, dims*8]
        else:
            dims = [dims[0]//2] + dims

        self.first_conv = ConvX(3, dims[0], 1, 3, 2, act_type=act_type)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(layers))]

        self.layer1 = self._make_layers(dims[0], dims[1], layers[0], stride=2, drop_path=dpr[:layers[0]])
        self.layer2 = self._make_layers(dims[1], dims[2], layers[1], stride=2, drop_path=dpr[layers[0]:sum(layers[:2])])
        self.layer3 = self._make_layers(dims[2], dims[3], layers[2], stride=2, drop_path=dpr[sum(layers[:2]):sum(layers[:3])])
        self.layer4 = self._make_layers(dims[3], dims[4], layers[3], stride=2, drop_path=dpr[sum(layers[:3]):sum(layers[:4])])

        head_dim = max(1024, dims[4])
        self.head = ConvX(dims[4], head_dim, 1, 1, 1, act_type=act_type)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = MlpHead(head_dim, num_classes, act_type=act_type)

        self.init_params(self)

    def _make_layers(self, inputs, outputs, num_block, stride, drop_path):
        layers = [DownBlock(inputs, outputs, stride, self.act_type, self.mlp_ratio, drop_path[0])]

        for i in range(1, num_block):
            layers.append(CNNBlock(outputs, outputs, 1, self.act_type, self.mlp_ratio, self.global_pool, self.local_pool, self.group_width, drop_path[i]))
            
        return nn.Sequential(*layers)

    def init_params(self, model):
        for name, m in model.named_modules():
            if isinstance(m, nn.Conv2d):
                if 'first' in name:
                    nn.init.normal_(m.weight, 0, 0.01)
                else:
                    nn.init.normal_(m.weight, 0, 1.0 / m.weight.shape[1])
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0001)
                nn.init.constant_(m.running_mean, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0001)
                nn.init.constant_(m.running_mean, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.first_conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        out = self.head(x)
        out = self.gap(out).flatten(1)
        out = self.classifier(out)
        return out

