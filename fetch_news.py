import json
import os
from datetime import datetime, timezone, timedelta
import feedparser
import requests
from google import genai
from google.genai import types

RSS_FEEDS = [
    ("OpenAI News", "https://openai.com/news/rss.xml"),
    ("Google DeepMind", "https://deepmind.google/blog/rss.xml"),
    ("Hugging Face", "https://huggingface.co/blog/feed.xml"),
    ("The Verge AI", "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml"),
    ("TechCrunch AI", "https://techcrunch.com/category/artificial-intelligence/feed/"),
    ("MIT Tech Review", "https://www.technologyreview.com/topic/artificial-intelligence/feed"),
    ("MarkTechPost", "https://www.marktechpost.com/feed/"),
    ("WIRED AI", "https://www.wired.com/feed/tag/ai/latest/rss"),
    ("VentureBeat AI", "https://venturebeat.com/category/ai/feed/"),
    ("Latent Space", "https://www.latent.space/feed"),
    ("Import AI", "https://importai.substack.com/feed"),
    ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/technology-lab"),
]

def fetch_articles():
    articles = []
    headers = {"User-Agent": "Mozilla/5.0 (AI-Pulse-Bot/1.0)"}
    for source_name, url in RSS_FEEDS:
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            feed = feedparser.parse(resp.content)
            for entry in feed.entries[:4]:
                title = entry.get("title", "").strip()
                summary = entry.get("summary", entry.get("description", ""))[:300].strip()
                link = entry.get("link", "")
                if title:
                    articles.append(f"[{source_name}] {title} | {summary} | {link}")
        except Exception as e:
            print(f"Hata ({source_name}): {e}")
    return articles[:40]

def generate_report(articles, today_str):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    articles_text = "\n".join(articles)

    prompt = f"""
Bugünün tarihi: {today_str}.
Aşağıda global yapay zeka haber sitelerinden çekilen güncel başlıklar var:

{articles_text}

Görevin: Bunları analiz et, tekrar edenleri ele ve 2-3 dakikada okunabilecek harika bir günlük yapay zeka raporu hazırla.
Raporu HEM Türkçe (tr) HEM de A2-B1 seviyesinde akıcı, anlaşılır İngilizce (en) olarak üret.

Sadece aşağıdaki JSON formatında yanıt ver:
{{
  "date": "{today_str}",
  "tr": {{
    "headline": "Günün en dikkat çekici tek cümlelik manşeti",
    "tldr": "Bugün yapay zeka dünyasında neler olduğunu özetleyen 2 cümlelik giriş",
    "news": [
      {{
        "category": "Yeni Model / Sektör / Araç / Araştırma",
        "title": "Haber başlığı",
        "summary": "2-3 cümlelik net ve herkesin anlayacağı özet",
        "why_it_matters": "Bu gelişme neden önemli? (1 kısa cümle)",
        "source": "Kaynak adı"
      }}
    ],
    "tool_spotlight": {{
      "name": "Günün Yapay Zeka Aracı (ör: Perplexity, Cursor, Claude, NotebookLM vb.)",
      "best_for": "En çok hangi işte iyi?",
      "tip": "Hemen denenebilecek 1-2 cümlelik pratik kullanım ipucu"
    }},
    "founder_story": {{
      "title": "Bir YZ kurucusu veya şirketi hakkında kısa başlık (ör: Demis Hassabis, Dario Amodei, Jensen Huang vb.)",
      "story": "İlham verici, 3-4 cümlelik kısa hikaye"
    }}
  }},
  "en": {{
    "headline": "Same daily headline in clear, natural English",
    "tldr": "2-sentence intro in simple English",
    "news": [
      {{
        "category": "New Model / Industry / Tool / Research",
        "title": "News title",
        "summary": "2-3 sentences clear summary",
        "why_it_matters": "Why it matters in 1 short sentence",
        "source": "Source name"
      }}
    ],
    "tool_spotlight": {{
      "name": "Same AI tool name",
      "best_for": "What it is best for",
      "tip": "Practical tip in simple English"
    }},
    "founder_story": {{
      "title": "Same founder/company title in English",
      "story": "Inspiring 3-4 sentence story in clear English"
    }}
  }}
}}

Kurallar:
- "news" listesinde tam olarak 5 önemli haber olsun.
- Akrabaların da rahatça anlayabileceği sade, akıcı bir dil kullan; teknik terimleri kısaca açıkla.
"""

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.7,
        ),
    )
    return json.loads(response.text)

def main():
    tr_tz = timezone(timedelta(hours=3))
    today_str = datetime.now(tr_tz).strftime("%Y-%m-%d")

    articles = fetch_articles()
    if not articles:
        raise RuntimeError("Hiç haber çekilemedi.")

    report = generate_report(articles, today_str)

    data_file = "data.json"
    if os.path.exists(data_file):
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"updated_at": today_str, "reports": []}

    # Aynı günün raporu varsa güncelle, yoksa başa ekle
    reports = [r for r in data.get("reports", []) if r.get("date") != today_str]
    reports.insert(0, report)
    data["updated_at"] = today_str
    data["reports"] = reports[:30]

    with open(data_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"{today_str} raporu başarıyla oluşturuldu!")

if __name__ == "__main__":
    main()
