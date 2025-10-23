#every real world model will use dataset+dataloader

from torch.utils.data import Dataset, DataLoader
import torch

class MyDataset(Dataset):
    def __init__(self):
        self.X=torch.rand(100,10)
        self.y=torch.rand(100,1)

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self,i):
        return self.X[i], self.y[i]
    
dataset=MyDataset()
loader=DataLoader(dataset, batch_size=16, shuffle=True)

for X, y in loader:
    print(X.shape, y.shape)
    break
