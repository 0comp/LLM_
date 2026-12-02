import torch 
DT = torch.float32
DEV = torch.device("cuda")
from collections import Counter
import re





#s_to_t = {ch:i for i,ch in enumerate(chars)}
#t_to_s = {i:ch for i,ch in enumerate(chars)}

#encode = lambda s: [s_to_t[c] for c in s]
#decode = lambda l: "".join([t_to_s[i] for i in l])

#data = torch.tensor(encode(text), dtype=torch.long, device=DEV)


#n = int(0.9 * len(data))
with open("shakespeare.txt", 'r', encoding="utf-8") as f:
            text = f.read()
print("read data")
#train_data =  data[:n]
#val_data = data[n:]


class Tokens:
    def __init__(self, data, vocab_size):
        
        self.tokens = sorted(list(set(data)))
        self.vocab_size = vocab_size
        

        words = re.findall(r" ?\w+| ?[^\w\s]+|\s+", data)
        self.data = Counter(tuple(word) for word in words)


        self.pair_counts = Counter()
        for word, count in self.data.items():  
                    for left, right in zip(word, word[1:]):
                        self.pair_counts[(left, right)] += count
        self.merge(self.vocab_size)
        
        self.s_to_t = {ch:i for i,ch in enumerate(self.tokens)}
        self.t_to_s = {i:ch for i,ch in enumerate(self.tokens)}
        
        self.encode = lambda s: [self.s_to_t[c] for c in s]
        self.decode = lambda l: "".join([self.t_to_s[i] for i in l])

        
        pass

    def merge_one(self):
    # 1. count pairs inside every wordd
           
        

    # 2. stop if no pairs are left, otherwise pick the winner
        if not self.pair_counts:
            return self.data, None, len(self.tokens)
        left_symbol, right_symbol = max(self.pair_counts, key=self.pair_counts.get)
        merge = left_symbol + right_symbol

    # 3. merge the winning pair inside every word
        new_data = {}
        for word, count in self.data.items():
            if left_symbol not in word:
                new_data[word] = count
                continue
            merged_tokens = []
            position = 0
            while position < len(word):
                has_next_symbol = position < len(word) - 1
                if (has_next_symbol
                        and left_symbol == word[position]
                        and right_symbol == word[position + 1]):
                    merged_tokens.append(merge)
                    position += 2
                else:
                    merged_tokens.append(word[position])
                    position += 1
             
            for left, right in zip(word, word[1:]):
                self.pair_counts[(left, right)] -= count
            for left, right in zip(merged_tokens, merged_tokens[1:]):
                self.pair_counts[(left, right)] += count 
            new_data[tuple(merged_tokens)] = count
        self.pair_counts = +self.pair_counts
    # 4. hand back the new words and the new token
        return new_data, merge, len(self.tokens)

    def merge(self, wanted_vocab_size):
        tokens = []
        count = 0
        while count < wanted_vocab_size-1:
            full, tokens, count = self.merge_one()
            
            if tokens == None:
                  break
            self.data = full
            self.tokens.append(tokens)
            if count % 100 == 0:     
                print(count)   
        pass
        
        


data = Tokens(text)
data.merge(2000)