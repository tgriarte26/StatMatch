import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import euclidean_distances
from nba_api.stats.static import players
from nba_api.stats.endpoints import playercareerstats
from math import pi

def get_player_stats(player_name):
  player_dict = players.find_players_by_full_name(player_name)
  if len(player_dict) == 0:
    print(f"Player '{player_name}' not found.")
    return None, None
  
  player_id = player_dict[0]['id']
  career = playercareerstats.PlayerCareerStats(player_id=player_id)
  stats_df = career.get_data_frames()[0]

  last_season = stats_df.iloc[-1]

  features = ['PTS', 'REB', 'AST', 'STL', 'BLK', 'FG_PCT', 'FG3_PCT', 'FT_PCT']
  stats = last_season[features].to_dict()

  return player_dict[0]['full_name'], stats

full_name, stats = get_player_stats("LeBron James")
print(f"{full_name} stats:")
print(stats)

player_names = [
  "LeBron James",
  "Stephen Curry",
  "Kevin Durant",
  "Giannis Antetokounmpo",
  "James Harden",
  "Kawhi Leonard"
]

dataset = {}

for name in player_names:
  full_name, stats = get_player_stats(name)
  if stats: 
    dataset[full_name] = stats

df = pd.DataFrame(dataset).T
print("\nPlayer dataset:")
print(df)

def find_similar_players(target_player, dataset, top_n=5) :
  if target_player not in dataset:
    print(f"{target_player} not in dataset!")
    return []

  df = pd.DataFrame(dataset).T
  scaler = MinMaxScaler()
  df_scaled = pd.DataFrame(scaler.fit_transform(df), index=df.index, columns=df.columns)

  target_stats = df_scaled.loc[target_player].values.reshape(1, -1)

  distances = euclidean_distances(df_scaled, target_stats).flatten()

  similarity_df = pd.DataFrame({
    'Player': df_scaled.index,
    'Distance': distances
  }).sort_values('Distance')

  similar_players = similarity_df[similarity_df['Player'] != target_player].head(top_n)
  return similar_players

target = "LeBron James"
similar_players = find_similar_players(target, dataset)
print(f"\nTop similar players to {target}:")
print(similar_players)

import matplotlib.pyplot as plt
from math import pi

def plot_radar(target_player, similar_players, dataset):
    """
    Plot a radar chart comparing the target player
    with the top similar players.
    """
    players_to_plot = [target_player] + list(similar_players['Player'])
    
    # Convert dataset to DataFrame
    stats_df = pd.DataFrame({p: dataset[p] for p in players_to_plot}).T

    # Normalize stats for radar chart (0-1 scale)
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    stats_scaled = pd.DataFrame(scaler.fit_transform(stats_df), 
                                index=stats_df.index, 
                                columns=stats_df.columns)

    categories = list(stats_scaled.columns)
    N = len(categories)

    # Compute angles for radar chart
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]  # close the loop

    plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    # Plot each player
    for player in stats_scaled.index:
        values = stats_scaled.loc[player].tolist()
        values += values[:1]  # close the loop
        ax.plot(angles, values, label=player)
        ax.fill(angles, values, alpha=0.1)

    plt.xticks(angles[:-1], categories)
    plt.title(f"Player Similarity Radar Chart - {target_player}")
    plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.show()

# -----------------------------
# Example usage
target = "Stephen Curry"
similar_players = find_similar_players(target, dataset)
if not similar_players.empty:
    print("\nTop similar players:")
    print(similar_players)
    plot_radar(target, similar_players, dataset)
else:
    print("No similar players found.")