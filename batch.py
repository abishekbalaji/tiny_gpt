import torch
from tokenizer import training_data, val_data, decode_txt

block_size = 8
batch_size = 4


def get_batch(split):
    data = training_data if split == "train" else val_data
    starts = torch.randint(0, len(data) - block_size, (batch_size,))
    print(starts)
    x_tmp = [data[i : i + block_size] for i in starts]
    y_tmp = [data[i + 1 : i + block_size + 1] for i in starts]

    x_stack = torch.stack(x_tmp)
    y_stack = torch.stack(y_tmp)
    return x_stack, y_stack


if __name__ == "__main__":
    for i in range(2):
        x, y = get_batch("train")
        print(x.shape, y.shape)
        print(x[0], y[0])
        print(decode_txt(x[0].tolist()))
