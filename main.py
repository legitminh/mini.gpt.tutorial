
def main():
    with open('input.txt', 'r') as f:
        text = f.read()
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    # print(''.join(chars))
    # print(vocab_size)

    stoi = {ch: i for i,ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])

    #encode entire text dataset and store in a Tensor
    import torch
    data = torch.tensor(encode(text), dtype=torch.long) # tensor of the whole text
    # print(data.shape, data.dtype)
    # print(data[:1000])

    # validatino split
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]


    block_size = 8 # to save compute, we train with text segments
    # print(train_data[:block_size+1])

    x = train_data[:block_size]
    y = train_data[1:block_size+1]
    for t  in range(block_size):
        context = x[:t+1]
        target = y[t]
        # print(f"Context: {context}, Target: {target}")
    
    torch.manual_seed(1337)
    batch_size = 4 # how many 9independent sequences will we proces in parallel?
    block_size = 8 # what is the maximum context length for predictions

    def get_batch(split):
        data = train_data if split == 'train' else val_data
        offset = torch.randint(len(data) - block_size, (batch_size,)) # a batch of starting indices

        # stack of sequences, x[0:i+1] is input, y[i] is next token
        x = torch.stack([data[i:i+block_size] for i in offset])
        y = torch.stack([data[i+1:i+block_size+1] for i in offset])
        return x, y

    xb, yb = get_batch('train')
    # print(f"xb: {xb}\n yb: {yb}")

    for b in range(batch_size):
        for output_token_index in range(block_size):
            context = xb[b][0: output_token_index+1]
            target = yb[b][output_token_index]
            # print(f"Context: {context}, Target: {target}")
    
    # make neural network, bigram
    import torch
    import torch.nn as nn
    from torch.nn import functional as F
    torch.manual_seed(1337)

    class BigramLM(nn.Module):
        def __init__(self, vocab_size):
            super().__init__()
            #each token directly reads off the logits for the next token from a lookup table
            self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
            #value j of row i represent the pre-softmax value (logits) for the next token is j given this token is i.

        def forward(self, idx, targets):
            logits = self.token_embedding_table(idx) #(B,T,C)

            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss2 = F.cross_entropy(logits, targets)

            return logits, loss2






if __name__ == "__main__":
    main()
