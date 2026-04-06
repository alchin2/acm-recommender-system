import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter

def load_data(history_path, music_info_path):
    print("Loading data...")
    uhist = pd.read_csv(history_path, encoding='latin1', on_bad_lines='skip', engine='python', quoting=3)
    music = pd.read_csv(music_info_path, encoding='latin1', on_bad_lines='skip')
    return uhist, music

def filter_data(uhist, min_user_listens=15, min_song_listens=50):
    user_counts = uhist['user_id'].value_counts()
    song_counts = uhist['ï»¿track_id'].value_counts()

    uhist = uhist[uhist['user_id'].isin(user_counts[user_counts >= min_user_listens].index)]
    uhist = uhist[uhist['ï»¿track_id'].isin(song_counts[song_counts >= min_song_listens].index)]
    print(f"Data density filtered. Remaining interactions: {len(uhist)}")
    return uhist

def prepare_data(uhist):
    train_df, test_df = train_test_split(uhist, test_size=0.2, random_state=42)
    users = train_df['user_id'].unique()
    songs = train_df['ï»¿track_id'].unique()
    user_to_index = {u: i for i, u in enumerate(users)}
    song_to_index = {s: i for i, s in enumerate(songs)}
    all_songs = list(songs)
    
    user_dict = {u: set(t) for u, t in train_df.groupby('user_id')['ï»¿track_id']}
    
    return train_df, test_df, user_to_index, song_to_index, all_songs, user_dict

def extract_audio_features(music, song_to_index):
    from sklearn.preprocessing import StandardScaler
    import numpy as np

    features = ['danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness', 
                'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
    
    # Fill NA and get the subset
    music_features = music.copy()
    music_features[features] = music_features[features].fillna(0)
    
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(music_features[features])
    
    # Create a mapping from song_id to its feature vector
    song_features = {}
    for idx, row in music_features.iterrows():
        song_id = row['track_id'] if 'track_id' in row else row.get('ï»¿track_id')
        if song_id in song_to_index:
            song_features[song_id] = scaled_features[idx]
            
    return song_features

