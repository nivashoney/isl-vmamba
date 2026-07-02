from PIL import Image
from torchvision import transforms
import torch.nn as nn
img=Image.open("train/Indian/3/1.jpg")

totensor=transforms.ToTensor()
Tensored_img=totensor(img)
print(Tensored_img.max())
patch_size=4
C,H,W=Tensored_img.shape
print((H//patch_size)*(W//patch_size))
patch=Tensored_img[:,0:4,0:4]
print(patch.shape)
patch=patch.flatten()
print(patch.shape)
print("Nextw we are  planning to do the linear projection of the token ")
patch_lp=nn.Linear(patch.shape[0],96)
token=patch_lp(patch)
print(token)