import torch

#scalars, vectors, matrices

a=torch.tensor(3.0)
b=torch.tensor([(1.0),(2.0),(3.0)])
c=torch.tensor([[1.0,2.0],[3.0,4.0]])

print(a.shape)
print(b.shape)
print(c.shape)

print(a*10)
print(c@c)
print(b.mean(),b.std())