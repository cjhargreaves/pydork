import torch

text = open("../data/tinyshakespeare/input.txt").read()
chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = { ch:i for i,ch in enumerate(chars)  }
itos = { i:ch for i,ch in enumerate(chars)  }

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# encode the entire dataset
data = torch.tensor(encode(text), dtype=torch.long)


# separate into train and validation
# training - 90%
# validation - 10%
# helps us to understand if our model overfits

n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

# sample on chunks of the dataset
block_size = 8
train_data[:block_size+1]

x = train_data[:block_size]
y = train_data[1:block_size+1]
