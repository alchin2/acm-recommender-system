import gradio as gr
from collections import Counter
from data_processing import load_data, filter_data, prepare_data, extract_audio_features
from train import train_model

# The notebook code is somewhat procedural. 
# We're loading and caching globally to supply gradio scope.
uhist, music = load_data('User Listening History.csv', 'Music Info.csv')
uhist = filter_data(uhist)
train_df, test_df, user_to_index, song_to_index, all_songs, user_dict = prepare_data(uhist)

users = train_df['user_id'].unique()
songs = train_df['ï»¿track_id'].unique()

song_features = extract_audio_features(music, song_to_index)

song_to_users = {s: set(u) for s, u in train_df.groupby('ï»¿track_id')['user_id']}

# Train
model = train_model(train_df, len(users), len(songs), user_to_index, song_to_index, all_songs, user_dict)

def get_similar_songs(song_selection, k=5):
    try:
        song_input = song_selection.split(" — ")[0] if " — " in song_selection else song_selection
        match = music[music['name'].str.contains(song_input, case=False, na=False)]

        if match.empty:
            return f"Could not find '{song_input}'. Try a different song name."

        target_sid = match.iloc[0]['ï»¿track_id']
        actual_name = match.iloc[0]['name']
        actual_artist = match.iloc[0]['artist']

        target_users = song_to_users.get(target_sid, set())
        if not target_users:
            return f"Found '{actual_name}', but it has no listener data in our filtered set."

        candidates = Counter()
        for user in target_users:
            for potential_song in user_dict.get(user, set()):
                if potential_song != target_sid:
                    candidates[potential_song] += 1

        result = f"### Because you liked '{actual_name}' by {actual_artist}:\n"
        for i, (s_id, count) in enumerate(candidates.most_common(k)):
            meta = music[music['ï»¿track_id'] == s_id]
            if not meta.empty:
                s_name = meta.iloc[0]['name']
                s_artist = meta.iloc[0]['artist']
                result += f"{i+1}. **{s_name}** — {s_artist}\n"

        return result
    except Exception as e:
        return f"Error: {str(e)}"

def start_gradio():
    sample_list = (music['name'] + " — " + music['artist']).unique().tolist()
    
    interface = gr.Interface(
        fn=get_similar_songs,
        inputs=gr.Dropdown(choices=sample_list, label="Select a Song (Artist included)", allow_custom_value=True),
        outputs=gr.Markdown(label="Recommendations"),
        title="Spotify Recommender System",
        description="Pick a track to find 5 similar songs based on user listening patterns.",
        theme="glass"
    )
    interface.launch(share=True)

if __name__ == "__main__":
    start_gradio()
