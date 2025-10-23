import torch
import torch.nn as nn

X=torch.tensor([[1.0],[2.0],[3.0],[4.0]])
y=torch.tensor([[3.0],[5.0],[7.0],[9.0]])

model=nn.Linear(1,1)
#weights and bias are automatically created and initialized randomly
criterion=nn.MSELoss()#loss function
optimizer=torch.optim.SGD(model.parameters(), lr=0.01)#optimizer
for epoch in range(1000):
    optimizer.zero_grad() #clearing old gradients
    y_pred=model(X)
    loss=criterion(y_pred,y)
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

print("Trained weights:", list(model.parameters()))


"""
[Done] exited with code=0 in 0.871 seconds

[Running] /Users//Desktop/LearningTorch/.venv/bin/python -u "/Users//Desktop/LearningTorch/04_training_loop.py"
Epoch 0, Loss: 81.4282
Epoch 100, Loss: 0.0003
Epoch 200, Loss: 0.0002
Epoch 300, Loss: 0.0001
Epoch 400, Loss: 0.0000
Epoch 500, Loss: 0.0000
Epoch 600, Loss: 0.0000
Epoch 700, Loss: 0.0000
Epoch 800, Loss: 0.0000
Epoch 900, Loss: 0.0000
Trained weights: [Parameter containing:
tensor([[2.0010]], requires_grad=True), Parameter containing:
tensor([0.9971], requires_grad=True)]


basically the compiler understand that y=2x+1"""