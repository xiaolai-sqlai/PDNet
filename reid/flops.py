import torch, math
from thop import profile, clever_format
from network.gsvit import Attention
from network.dbn import DBN


def count_attention_cell(m: Attention, x: torch.Tensor, y: torch.Tensor):
    B, H, G, N, d = x[0].shape
    total_ops = B* H * G  * N * d * N
    total_ops += B * H * G * N * N * 4
    total_ops += B * H * G * N * N * d
    m.total_ops += total_ops


if __name__=="__main__":
    custom_ops = {Attention: count_attention_cell}
    # custom_ops = {}
    input = torch.randn(1, 3, 384, 128)

    model = DBN(num_classes=751, num_parts=[1,2], feat_num=256, net="small", top_ratio=1.00)

    model.eval()
    print(model)
    
    macs, params = profile(model, inputs=(input, ), custom_ops=custom_ops)
    macs, params = clever_format([macs, params], "%.3f")
    
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print('Flops:  ', macs)
    print('Params: ', params)


