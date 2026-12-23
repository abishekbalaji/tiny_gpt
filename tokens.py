from collections import Counter
import torch
import torch.nn.functional as F

ids = list("low lower lowest".encode("utf-8"))
print(ids)
for new_id in range(256, 260):
    pairs = Counter(zip(ids, ids[1:]))
    print(f"new_id: {new_id}, pairs: {pairs}")
    pair = max(pairs, key=pairs.get)
    print(f"pair: {pair}")
    merged, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    print(f"merged: {merged}")
    print(f"merge {pair} -> {new_id}: {len(ids)} -> {len(merged)} tokens")
    ids = merged


data = torch.tensor([18, 47, 56, 57, 58, 1, 15, 47, 58])
block_size = 4
x = data[:block_size]
y = data[1 : block_size + 1]

for i in range(block_size):
    print(f"Given: {x[: i + 1].tolist()}, predict: {y[i].item()}")


logits = torch.tensor([2.0, 1.0, 0.1])  # raw scores for 3 tokens
probs = F.softmax(logits, dim=0)
print(probs)
print(-torch.log(probs[0]))  # loss if token 0 was correct
print(-torch.log(probs[2]))  # loss if token 2 was correct
print(F.softmax(logits / 0.5, dim=0))  # low temperature: sharper
print(F.softmax(logits / 2.0, dim=0))  # high temperature: flatter
