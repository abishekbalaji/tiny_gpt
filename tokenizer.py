import torch
from pathlib import Path

path = Path(__file__).parent / "input.txt"

with open(path, mode="r", encoding="utf-8") as data:
    str_data = data.read()


keys = sorted(set(str_data))

vocab_size = len(keys)

char_to_id = {ch: i for i, ch in enumerate(keys)}

id_to_char = {i: ch for i, ch in enumerate(keys)}


def encode_txt(txt: str) -> list[int]:
    return [char_to_id[ch] for ch in txt]


def decode_txt(nums: list[int]) -> str:
    return "".join(id_to_char[x] for x in nums)


encoded_data = torch.tensor(encode_txt(str_data), dtype=torch.long)

training_data_len = int(0.9 * len(encoded_data))


training_data = encoded_data[:training_data_len]
val_data = encoded_data[training_data_len:]

if __name__ == "__main__":
    print(keys)
    print(char_to_id)
    print(id_to_char)
    print(len(encoded_data))
    print(training_data_len)
    print(decode_txt(encode_txt("hello")))
