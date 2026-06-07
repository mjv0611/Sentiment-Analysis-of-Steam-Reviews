# Load, clean, EDA, and split the scraped Steam reviews dataset.
# Run before train.py.

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # no display needed
from sklearn.model_selection import train_test_split

DATA_IN   = "data/steam_reviews_dataset.csv"
TRAIN_OUT = "data/train.csv"
DEV_OUT   = "data/dev.csv"
TEST_OUT  = "data/test.csv"
os.makedirs("results", exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(DATA_IN)
print(f"  Raw shape: {df.shape}")

print("\nCleaning...")

# Dwarf Fortress returned only 2 reviews from the API
game_counts = df['game'].value_counts()
valid_games = game_counts[game_counts >= 100].index
df = df[df['game'].isin(valid_games)]
print(f"  After dropping low-count games: {len(df):,} rows, {df['game'].nunique()} games")

df = df.dropna(subset=['review', 'label'])

df['review'] = df['review'].astype(str).str.strip()
df = df[df['review'].str.len() > 0]

df['label'] = df['label'].astype(int)

print(f"  After cleaning: {len(df):,} rows")
print(f"  Label distribution:\n{df['label'].value_counts(normalize=True).round(3).to_string()}")

print("\nGenerating EDA plots...")

# class distribution
fig, ax = plt.subplots(figsize=(5, 4))
df['label'].value_counts().sort_index().plot(kind='bar', ax=ax,
    color=['coral', 'steelblue'], edgecolor='white')
ax.set_xticks([0, 1])
ax.set_xticklabels(['Not Recommended (0)', 'Recommended (1)'], rotation=0)
ax.set_ylabel('Count')
ax.set_title('Overall class distribution')
plt.tight_layout()
plt.savefig('results/class_dist.png', dpi=150)
plt.close()
print("  Saved results/class_dist.png")

# per-game positive rate
per_game = df.groupby('game')['label'].agg(['mean', 'count'])
per_game.columns = ['pos_rate', 'n_reviews']
per_game = per_game.sort_values('pos_rate')

fig, ax = plt.subplots(figsize=(10, 9))
bars = ax.barh(per_game.index, per_game['pos_rate'], color='steelblue', edgecolor='white')
ax.axvline(0.5, color='red', linestyle='--', linewidth=1, label='50% threshold')
ax.set_xlabel('Proportion of Recommended reviews')
ax.set_title('Positive rate by game (sorted)')
ax.legend()
plt.tight_layout()
plt.savefig('results/per_game_pos_rate.png', dpi=150)
plt.close()
print("  Saved results/per_game_pos_rate.png")

# review length distribution
df['word_count'] = df['review'].str.split().str.len()
print(f"\n  Review length stats:\n{df['word_count'].describe().round(1).to_string()}")
print(f"  Under 5 words:  {(df['word_count'] < 5).sum():,}")
print(f"  Over 512 words: {(df['word_count'] > 512).sum():,}")

fig, ax = plt.subplots(figsize=(10, 4))
df['word_count'].clip(upper=300).hist(bins=60, ax=ax, color='steelblue', edgecolor='white')
ax.set_xlabel('Word count (clipped at 300)')
ax.set_ylabel('Count')
ax.set_title('Review length distribution')
plt.tight_layout()
plt.savefig('results/length_dist.png', dpi=150)
plt.close()
print("  Saved results/length_dist.png")

print("\nSplitting dataset (80/10/10 stratified)...")

train_df, temp_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df['label']
)
dev_df, test_df = train_test_split(
    temp_df, test_size=0.5, random_state=42, stratify=temp_df['label']
)

print(f"  Train: {len(train_df):,}  Dev: {len(dev_df):,}  Test: {len(test_df):,}")
print(f"  Train pos rate: {train_df['label'].mean():.3f}")
print(f"  Dev pos rate:   {dev_df['label'].mean():.3f}")
print(f"  Test pos rate:  {test_df['label'].mean():.3f}")

train_df.to_csv(TRAIN_OUT, index=False)
dev_df.to_csv(DEV_OUT,   index=False)
test_df.to_csv(TEST_OUT,  index=False)

print(f"\nSaved splits to data/")
print("Done. Run train.py next.")
