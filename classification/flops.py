import torch, math
from thop import profile, clever_format
from pdnet import PDNet
if __name__=="__main__":
    custom_ops = {}
    input = torch.randn(1, 3, 224, 224)

    model = PDNet(dims=[32,64,128,256], layers=[2,3,8,2], mlp_ratio=3.0, act_type="gelu", drop_path_rate=0.00)
    # model = PDNet(dims=[40,80,160,320], layers=[3,5,10,3], mlp_ratio=3.0, act_type="gelu", drop_path_rate=0.02)
    # model = PDNet(dims=[48,96,192,384], layers=[3,5,11,3], mlp_ratio=3.0, act_type="gelu", drop_path_rate=0.05)

    # model = PDNet(dims=[96,192,384,768], layers=[3,5,11,3], mlp_ratio=2.0, act_type="gelu", drop_path_rate=0.15)
    # model = PDNet(dims=[128,256,512,1024], layers=[4,7,21,4], mlp_ratio=1.5, act_type="gelu", drop_path_rate=0.25)
    # model = PDNet(dims=[192,384,768,1536], layers=[5,9,27,5], mlp_ratio=1.0, act_type="gelu", drop_path_rate=0.40)
    
    model.eval()
    print(model)
    
    macs, params = profile(model, inputs=(input, ), custom_ops=custom_ops)
    macs, params = clever_format([macs, params], "%.3f")
    
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print('Flops:  ', macs)
    print('Params: ', params)

