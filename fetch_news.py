import json
import os
import time
from datetime import datetime, timezone, timedelta
import feedparser
import requests
from google import genai
from google.genai import types

RSS_FEEDS = [
    ("OpenAI News", "https://openai.com/news/rss.xml"),
    ("Google DeepMind", "https://deepmind.google/blog/rss.xml"),
    ("Hugging Face", "https://huggingface.co/blog/feed.xml"),
    ("a16z", "https://a16z.com/feed/"),
    ("Growth Unhinged (Kyle Poyar)", "https://www.growthunhinged.com/feed"),
    ("Lenny's Newsletter", "https://www.lennysnewsletter.com/feed"),
    ("One Useful Thing (Ethan Mollick)", "https://www.oneusefulthing.org/feed"),
    ("Simon Willison", "https://simonwillison.net/atom/everything/"),
    ("Ahead of AI (Sebastian Raschka)", "https://magazine.sebastianraschka.com/feed"),
    ("Latent Space", "https://www.latent.space/feed"),
    ("Import AI", "https://importai.substack.com/feed"),
    ("TechCrunch AI", "https://techcrunch.com/category/artificial-intelligence/feed/"),
    ("The Verge AI", "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml"),
    ("MIT Tech Review", "https://www.technologyreview.com/topic/artificial-intelligence/feed"),
    ("WIRED AI", "https://www.wired.com/feed/tag/ai/latest/rss"),
    ("VentureBeat AI", "https://venturebeat.com/category/ai/feed/"),
    ("MarkTechPost", "https://www.marktechpost.com/feed/"),
    ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/technology-lab"),
]

def fetch_articles():
    articles = []
    headers = {"User-Agent": "Mozilla/5.0 (AI-Pulse-Bot/2.0)"}
    for source_name, url in RSS_FEEDS:
        try:
            resp = requests.get(url, headers=headers, timeout=8)
            feed = feedparser.parse(resp.content)
            for entry in feed.entries[:4]:
                title = entry.get("title", "").strip()
                summary = entry.get("summary", entry.get("description", ""))[:320].strip()
                link = entry.get("link", "").strip()
                if title and link:
                    articles.append(f"[{source_name}] BAŞLIK: {title} | ÖZET: {summary} | LINK: {link}")
        except Exception as e:
            print(f"Hata ({source_name}): {e}")
    return articles[:60]

def get_candidate_models(client):
    models = ["gemini-3.8-flash"]
    try:
        for m in client.models.list():
            name = getattr(m, "name", "")
            actions = getattr(m, "supported_actions", []) or []
            clean_name = name.replace("models/", "")
            lower = clean_name.lower()
            if (
                "generateContent" in actions
                and "flash" in lower
                and not any(x in lower for x in ["image", "audio", "tts", "thinking", "exp", "2.0"])
                and clean_name not in models
            ):
                models.append(clean_name)
    except Exception as e:
        print(f"Yedek model listesi alınamadı: {e}")
    return models

def generate_report(articles, today_str):
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    articles_text = "\n".join(articles)

    prompt = f"""
Bugünün tarihi: {today_str}.
Aşağıda global yapay zeka haber sitelerinden, VC bloglarından (a16z vb.) ve uzman bültenlerinden (Kyle Poyar, Ethan Mollick, Simon Willison vb.) çekilen güncel içerikler ve orijinal linkleri var:

{articles_text}

Görevin: Bunları analiz et, tekrar edenleri ele ve 2-3 dakikada okunabilecek harika bir günlük yapay zeka raporu hazırla.
Raporu HEM Türkçe (tr) HEM de A2-B1 seviyesinde akıcı, anlaşılır İngilizce (en) olarak üret.

İÇERİK ÖNCELİKLERİ:
1. Öncelik dünyanın gittiği yönde olsun: yeni yapay zeka ajanları (AI Agents), neler yapabildikleri, yeni model yetenekleri, ürün/satış/büyüme stratejileri ve yeni teknolojiler.
2. Kripto, blockchain ve kriptografi gibi niş konuları önceliklendirme (kritik YZ bağlantısı yoksa alma).
3. a16z ve uzman bültenlerinden gelen stratejik analizlere ve araçlara mutlaka yer ver.

Sadece aşağıdaki JSON formatında yanıt ver:
{{
  "date": "{today_str}",
  "tr": {{
    "headline": "Günün en dikkat çekici tek cümlelik manşeti",
    "tldr": "Bugün yapay zeka dünyasında neler olduğunu özetleyen 2 cümlelik giriş",
    "news": [
      {{
        "ai_tag": "OpenAI / Google / Anthropic / Meta / xAI / Genel",
        "category": "AI Ajanları / Yeni Model / Ürün & Strateji / Araç / Araştırma",
        "topics": ["Kısa Konu 1", "Kısa Konu 2"],
        "importance": 9,
        "title": "Haber başlığı",
        "summary": "2-3 cümlelik net özet",
        "simple_summary": "Hiç teknik bilgisi olmayan birinin bile anlayacağı tam 2 cümlelik aşırı sade anlatım",
        "why_it_matters": "Bu gelişme neden önemli? (1 kısa cümle)",
        "source": "Haber sitesinin veya bültenin adı",
        "url": "Yukarıdaki listeden bu haberin BİREBİR orijinal LINK değeri"
      }}
    ],
    "tool_spotlight": {{
      "name": "Günün Yapay Zeka Aracı",
      "best_for": "En çok hangi işte iyi?",
      "tip": "Hemen denenebilecek 1-2 cümlelik pratik kullanım ipucu"
    }},
    "founder_story": {{
      "title": "Bir YZ kurucusu veya şirketi hakkında kısa başlık",
      "story": "İlham verici, 3-4 cümlelik kısa hikaye"
    }}
  }},
  "en": {{
    "headline": "Same daily headline in clear, natural English",
    "tldr": "2-sentence intro in simple English",
    "news": [
      {{
        "ai_tag": "Same ai_tag (OpenAI / Google / Anthropic / Meta / xAI / Genel)",
        "category": "AI Agents / New Model / Product & Strategy / Tool / Research",
        "topics": ["Short Topic 1", "Short Topic 2"],
        "importance": 9,
        "title": "News title",
        "summary": "2-3 sentences clear summary",
        "simple_summary": "Exactly 2 super simple, jargon-free sentences anyone can understand",
        "why_it_matters": "Why it matters in 1 short sentence",
        "source": "Same source name",
        "url": "Same exact original LINK from above"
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
- "news" listesinde tam olarak 8 önemli haber olsun ve önem sırasına göre sıralansın.
- "importance" 1-10 arası tam sayı olsun (en büyük 3 haber 9-10 alsın).
- "topics" her haber için 2-3 kısa ve tutarlı etiket içersin (ör: "AI Ajanları", "Kodlama", "Otomasyon", "Fiyatlandırma", "Video", "Açık Kaynak").
- "ai_tag" KESİNLİKLE şu 6 kelimeden biri olsun: "OpenAI", "Google", "Anthropic", "Meta", "xAI", "Genel".
- "url" alanına yukarıdaki listeden gerçek linki birebir yaz, asla link uydurma.
"""

    candidate_models = get_candidate_models(client)
    print(f"Denenebilecek modeller: {candidate_models}")

    last_error = None
    for model_name in candidate_models:
        try:
            print(f"Model deneniyor: {model_name}")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.7,
                ),
            )
            print(f"Başarılı model: {model_name}")
            return json.loads(response.text)
        except Exception as e:
            print(f"{model_name} başarısız oldu: {e}")
            last_error = e
            time.sleep(5)

    raise RuntimeError(f"Tüm modeller yoğun veya erişilemez durumda. Son hata: {last_error}")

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

    reports = [r for r in data.get("reports", []) if r.get("date") != today_str]
    reports.insert(0, report)
    data["updated_at"] = today_str
    data["reports"] = reports[:30]

    with open(data_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"{today_str} raporu başarıyla oluşturuldu!")

if __name__ == "__main__":
    main()
