import snscrape.modules.twitter as sntwitter
import pandas as pd

# ======================
# PARAMETER PENCARIAN
# ======================
query = "pendidikan Indonesia OR sekolah OR kurikulum"
limit = 500   # boleh 300–1000

data = []

for i, tweet in enumerate(sntwitter.TwitterSearchScraper(query).get_items()):
    if i >= limit:
        break

    data.append({
        "tanggal": tweet.date,
        "username": tweet.user.username,
        "full_text": tweet.content,
        "reply_to": tweet.inReplyToUser.username if tweet.inReplyToUser else None,
        "retweet_count": tweet.retweetCount,
        "like_count": tweet.likeCount
    })

df = pd.DataFrame(data)

# ======================
# SIMPAN KE CSV
# ======================
df.to_csv("data/eksternal/twitter_pendidikan_clean.csv", index=False, encoding="utf-8")

print("Scraping selesai. Jumlah data:", len(df))
