import torch
import torch.nn as nn

class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear=nn.Linear(1,1) #y=mx+b

    def forward(self,x):
         return self.linear(x)
        
#example usage
model=LinearModel()
print(list(model.parameters()))
x=torch.tensor([[1.0],[2.0],[3.0]])
print(model(x))
