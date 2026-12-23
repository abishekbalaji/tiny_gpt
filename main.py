import torch

# print(torch.cuda.is_available())
# print(torch.cuda.get_device_name(0))

x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
print(x.shape)
print(x.mean(dim=0))
print(x @ x.T)
print(x + torch.tensor([10.0, 20.0, 30.0]))

print(torch.zeros(1))
