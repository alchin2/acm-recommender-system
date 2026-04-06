import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from .models import NeuralFactorizer, MusicDataset

def train_model(train_df, users_len, songs_len, user_to_index, song_to_index, all_songs, user_dict, epochs=50):
    model = NeuralFactorizer(users_len, songs_len)
    dataset = MusicDataset(train_df, user_to_index, song_to_index, all_songs, user_dict)
    train_loader = DataLoader(dataset, batch_size=4096, shuffle=True)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    criterion = nn.MSELoss()

    print(f"Starting {epochs}-Epoch Training...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for u_idx, s_idx, target in train_loader:
            pred, u_emb, s_emb = model(u_idx, s_idx)
            loss = criterion(pred, target) + 1e-5 * (u_emb.norm() + s_emb.norm())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {epoch_loss/len(train_loader):.4f} | LR: {optimizer.param_groups[0]['lr']}")
    
    return model

