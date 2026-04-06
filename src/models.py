import torch
import torch.nn as nn
from torch.utils.data import Dataset
import random

class NeuralFactorizer(nn.Module):
    def __init__(self, num_users, num_songs, latentSize=32):
        super().__init__()
        self.user_factors = nn.Embedding(num_users, latentSize)
        self.song_factors = nn.Embedding(num_songs, latentSize)

    def forward(self, user_idx, song_idx):
        u_emb = self.user_factors(user_idx)
        s_emb = self.song_factors(song_idx)
        return (u_emb * s_emb).sum(dim=-1), u_emb, s_emb

class MusicDataset(Dataset):
    def __init__(self, df, user_to_index, song_to_index, all_songs, user_dict):
        self.u = df['user_id'].values
        self.s = df['ï»¿track_id'].values
        self.user_to_index = user_to_index
        self.song_to_index = song_to_index
        self.all_songs = all_songs
        self.user_dict = user_dict

    def __len__(self): return len(self.u) * 2

    def __getitem__(self, idx):
        real_idx = idx // 2
        user_id = self.u[real_idx]
        if idx % 2 == 0:
            song_id, target = self.s[real_idx], 1.0
        else:
            song_id = random.choice(self.all_songs)
            while song_id in self.user_dict.get(user_id, set()):
                song_id = random.choice(self.all_songs)
            target = 0.0
        return torch.tensor(self.user_to_index[user_id]), torch.tensor(self.song_to_index[song_id]), torch.tensor(target, dtype=torch.float32)
