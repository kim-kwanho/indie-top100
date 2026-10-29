"""51–100위에 필요한 음원 파일 목록을 출력한다."""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
songs = pd.read_csv(ROOT / "data" / "songs.csv")
songs["rank"] = songs["rank"].astype(int)
subset = songs[(songs["rank"] >= 51) & (songs["rank"] <= 100)].sort_values("rank")

print(f"{'rank':>4}  {'melon_song_id':>12}  {'파일명 (예시)':20}  title")
print("-" * 80)
for _, row in subset.iterrows():
    mid = int(row["melon_song_id"])
    print(f"{int(row['rank']):>4}  {mid:>12}  {str(mid)+'.wav':20}  {row['title']}")

print()
print("※ audio/ 폴더에 {melon_song_id}.wav / .mp3 / .flac 중 하나로 저장하면 됩니다.")
