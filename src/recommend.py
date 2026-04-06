import torch
import numpy as np
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity

def get_jaccard_recs(user_id, user_dict, song_to_users, k=10):
    history = user_dict.get(user_id, set())
    candidates = Counter()
    for item in history:
        for other_user in song_to_users.get(item, set()):
            for potential in user_dict.get(other_user, set()):
                if potential not in history: candidates[potential] += 1
    return [s for s, _ in candidates.most_common(k)]

def get_content_similarity_scores(target_song_id, song_features, all_songs):
    if target_song_id not in song_features:
        return {}
        
    target_vec = song_features[target_song_id].reshape(1, -1)
    
    # We only compute similarity for songs we have features for
    valid_songs = [s for s in all_songs if s in song_features]
    if not valid_songs:
        return {}
        
    feature_matrix = np.array([song_features[s] for s in valid_songs])
    similarities = cosine_similarity(target_vec, feature_matrix)[0]
    
    return {song_id: sim for song_id, sim in zip(valid_songs, similarities)}

def get_hybrid_rec(model, user_id, user_to_index, all_songs, user_dict, song_features, k=10):
    if user_id not in user_to_index: return all_songs[:k] # Fallback
    
    u_idx = torch.tensor([user_to_index[user_id]])
    u_vec = model.user_factors.weight.data[u_idx]
    s_vecs = model.song_factors.weight.data
    scores = torch.matmul(s_vecs, u_vec.T).squeeze().detach().cpu().numpy()

    # Get Collaborative Filtering Ranks
    cf_ranks = {all_songs[idx]: i for i, idx in enumerate(np.argsort(scores)[::-1][:200])}
    
    # Content-based ranks: Average similarity to songs the user has listened to
    listened = user_dict.get(user_id, set())
    content_scores = Counter()
    
    if listened and song_features:
        for past_song in list(listened)[:10]: # Check against a sample of history
            sim_scores = get_content_similarity_scores(past_song, song_features, all_songs)
            for s_id, score in sim_scores.items():
                content_scores[s_id] += score
                
    content_ranks = {s: i for i, (s, _) in enumerate(content_scores.most_common(200))}

    rrf_scores = {}
    for s_id in set(list(cf_ranks.keys()) + list(content_ranks.keys())):
        if s_id in listened: continue
        score = 0
        if s_id in cf_ranks: score += 1.0 / (cf_ranks[s_id] + 60)
        if s_id in content_ranks: score += 1.0 / (content_ranks[s_id] + 60)
        rrf_scores[s_id] = score

    return [x[0] for x in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]]
