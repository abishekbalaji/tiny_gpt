import torch

x = torch.tensor([1.0, 2.0, 3.0, 4.0])
y = torch.tensor([5.0, 8.0, 11.0, 14.0])  # the hidden rule to discover
w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
for step in range(501):
    loss = ((w * x + b - y) ** 2).mean()  # 1. forward + loss
    loss.backward()  # 2. gradients
    with torch.no_grad():
        w -= 0.05 * w.grad  # 3. step downhill
        b -= 0.05 * b.grad
    w.grad.zero_()
    b.grad.zero_()  # 4. reset gradients
    if step in (0, 10, 100, 500):
        print(step, round(loss.item(), 4), round(w.item(), 3), round(b.item(), 3))
