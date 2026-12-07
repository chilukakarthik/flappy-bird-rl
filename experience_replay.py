from collections import deque
import random

class ReplayMemory() :

    #Create FIFO queue - experience replay
    def __init__(self, maxlen, seed=None) :
        self.memory = deque([], maxlen=maxlen)

    def append(self, new_exp) : # for adding experiences
        self.memory.append(new_exp)

    def sample(self, sample_size) : # for extracting random samples from memory
        return random.sample(self.memory, sample_size)

    #curr buffer size
    def __len__(self) : # to find the length of memory (private function)
        return len(self.memory)