from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import torch
data_root="train/Indian"
img_size=128
batch_size=32
transform=transforms.Compose([
    transforms.Resize((img_size,img_size)),
    transforms.ToTensor()
])
full_dataset=datasets.ImageFolder(data_root,transform=transform)
print(len(full_dataset))
val_size=int(0.2*len(full_dataset))
train_size=len(full_dataset)-val_size
trainds, valds=random_split(full_dataset,[train_size,val_size])
print(len(full_dataset.classes))
print(train_size,val_size)
train_loader = DataLoader(trainds, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(valds, batch_size=batch_size, shuffle=False)
num_classes = len(full_dataset.classes)
class_names = full_dataset.classes
