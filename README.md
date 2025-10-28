# Hardware-Friendly Large Receptive Field ConvNet with Pooling Decomposition

## Results and Pre-trained Models
All weights are in [model](https://pan.baidu.com/s/1gbxelyMtGtA33xdfNwoivw?pwd=k6l0)

### ImageNet-1K trained models
| name | resolution |acc@1 | #params | FLOPs |
|:---:|:---:|:---:|:---:| :---:|
| PDNet-A | 224x224 | 79.5 | 6M | 0.4G |
| PDNet-P | 224x224 | 81.2 | 8M | 0.7G |
| PDNet-N | 224x224 | 82.8 | 10M | 1.3G |
| PDNet-T | 224x224 | 82.6 | 20M | 3.3G |
| PDNet-S | 224x224 | 83.9 | 37M | 6.5G |
| PDNet-B | 224x224 | 84.4 | 68M | 12.1G |

### ImageNet-1K fine-tuned models
| name | resolution |acc@1 | #params | FLOPs |
|:---:|:---:|:---:|:---:| :---:|
| PDNet-B | 384x384 | 85.4 | 68M | 35.7G |
