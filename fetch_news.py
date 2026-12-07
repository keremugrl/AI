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

VALID_TAGS = ["AI Ajanları", "OpenAI", "Google", "Anthropic", "Meta", "xAI", "Genel"]
AGENT_KEYWORDS = [
    "agent", "ajan", "otonom", "autonomous", "agentic", "mcp",
    "computer use", "operator", "workflow", "tool use", "multi-agent",
    "copilot", "devin", "openclaw", "crewai", "autogen", "langgraph"
]

def fetch_articles():
    articles = []
    headers = {"User-Agent": "Mozilla/5.0 (AI-Pulse-Bot/2.1)"}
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

def call_gemini_json(client, candidate_models, prompt):
    last_error = None
    for model_name in candidate_models:
        try:
            print(f"Model deneniyor: {model_name}")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.6,
                ),
            )
            print(f"Başarılı model: {model_name}")
            return json.loads(response.text)
        except Exception as e:
            print(f"{model_name} başarısız oldu: {e}")
            last_error = e
            time.sleep(4)
    raise RuntimeError(f"Tüm modeller yoğun veya erişilemez. Son hata: {last_error}")

def infer_tag_fallback(item):
    text = f"{item.get('title', '')} {item.get('summary', '')} {item.get('source', '')} {' '.join(item.get('topics', []))}".lower()
    if any(k in text for k in AGENT_KEYWORDS):
        return "AI Ajanları"
    if any(k in text for k in ["openai", "chatgpt", "gpt-", "sora", "sam altman"]):
        return "OpenAI"
    if any(k in text for k in ["google", "gemini", "deepmind", "veo", "notebooklm"]):
        return "Google"
    if any(k in text for k in ["anthropic", "claude", "dario amodei"]):
        return "Anthropic"
    if any(k in text for k in ["meta ", "llama", "zuckerberg", "muse"]):
        return "Meta"
    if any(k in text for k in ["xai", "grok", "elon musk"]):
        return "xAI"
    return "Genel"

def infer_for_whom_fallback(item, lang="tr"):
    text = f"{item.get('title', '')} {item.get('summary', '')} {item.get('category', '')}".lower()
    if lang == "en":
        if any(k in text for k in ["code", "developer", "api", "github", "open source", "model"]):
            return "Developers, AI Engineers"
        if any(k in text for k in ["startup", "pricing", "growth", "sales", "enterprise", "vc"]):
            return "Founders, Business Leaders"
        if any(k in text for k in ["agent", "workflow", "productivity", "tool"]):
            return "Professionals, Tech Teams, Students"
        return "Tech Enthusiasts, Students, Companies"
    else:
        if any(k in text for k in ["kod", "geliştirici", "api", "github", "açık kaynak", "model"]):
            return "Geliştiriciler, Yapay Zeka Mühendisleri"
        if any(k in text for k in ["girişim", "yatırım", "fiyat", "satış", "şirket", "kurumsal"]):
            return "Girişimciler, Şirket Yöneticileri"
        if any(k in text for k in ["ajan", "otomasyon", "verimlilik", "araç"]):
            return "Çalışanlar, Girişimciler, Öğrenciler"
        return "Teknoloji Meraklıları, Öğrenciler, Şirketler"

def normalize_item(item, lang="tr"):
    text = f"{item.get('title', '')} {item.get('summary', '')} {' '.join(item.get('topics', []))}".lower()
    is_agent = any(k in text for k in AGENT_KEYWORDS) or item.get("ai_tag") == "AI Ajanları"

    # Etiket düzeltme
    tag = item.get("ai_tag", "")
    if tag not in VALID_TAGS or tag == "Genel":
        tag = infer_tag_fallback(item)
    if is_agent:
        tag = "AI Ajanları"
    item["ai_tag"] = tag

    # Topics içine AI Ajanları etiketini de ekle
    topics = item.get("topics") if isinstance(item.get("topics"), list) else []
    agent_label = "AI Ajanları" if lang == "tr" else "AI Agents"
    if is_agent and not any(t.lower() in ["ai ajanları", "ai agents"] for t in topics):
        topics.insert(0, agent_label)
    item["topics"] = topics[:4]

    # Zorunlu alanları garanti altına al
    if not item.get("why_it_matters") or not str(item.get("why_it_matters")).strip():
        item["why_it_matters"] = (
            "Bu gelişme yapay zeka araçlarının günlük kullanımını ve sektörün yönünü doğrudan etkiliyor."
            if lang == "tr"
            else "This development directly shapes how AI tools are used across the industry."
        )
    if not item.get("for_whom") or not str(item.get("for_whom")).strip():
        item["for_whom"] = infer_for_whom_fallback(item, lang)

    return item

def generate_report(client, candidate_models, articles, today_str):
    articles_text = "\n".join(articles)

    prompt = f"""
Bugünün tarihi: {today_str}.
Aşağıda global yapay zeka haber sitelerinden, VC bloglarından (a16z vb.) ve uzman bültenlerinden (Kyle Poyar, Ethan Mollick, Simon Willison vb.) çekilen güncel içerikler ve orijinal linkleri var:

{articles_text}

Görevin: Bunları analiz et, tekrar edenleri ele ve 2-3 dakikada okunabilecek harika bir günlük yapay zeka raporu hazırla.
Raporu HEM Türkçe (tr) HEM de A2-B1 seviyesinde akıcı, anlaşılır İngilizce (en) olarak üret.

İÇERİK ÖNCELİKLERİ:
1. Öncelik dünyanın gittiği yönde olsun: yeni yapay zeka ajanları (AI Agents), otonom ajan araçları/platformları, yeni model yetenekleri, ürün/satış/büyüme stratejileri ve yeni teknolojiler.
2. Kripto, blockchain ve kriptografi gibi niş konuları önceliklendirme (kritik YZ bağlantısı yoksa alma).
3. Haberleri mümkün olduğunca "Genel" etiketine atma; gerçek şirketine veya ajanlarla ilgiliyse "AI Ajanları" etiketine yerleştir.

Sadece aşağıdaki JSON formatında yanıt ver:
{{
  "date": "{today_str}",
  "tr": {{
    "headline": "Günün en dikkat çekici tek cümlelik manşeti",
    "tldr": "Bugün yapay zeka dünyasında neler olduğunu özetleyen 2 cümlelik giriş",
    "news": [
      {{
        "ai_tag": "AI Ajanları / OpenAI / Google / Anthropic / Meta / xAI / Genel",
        "category": "AI Ajanları / Yeni Model / Ürün & Strateji / Araç / Araştırma",
        "topics": ["Kısa Konu 1", "Kısa Konu 2"],
        "importance": 9,
        "title": "Haber başlığı",
        "summary": "2-3 cümlelik net özet",
        "simple_summary": "Hiç teknik bilgisi olmayan birinin bile anlayacağı tam 2 cümlelik aşırı sade anlatım",
        "why_it_matters": "Bu gelişme neden önemli? (Zorunlu, net 1 cümle)",
        "for_whom": "Kimler için önemli? (Zorunlu, kısa liste: örn. Geliştiriciler, Girişimciler, Öğrenciler, Şirketler)",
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
        "ai_tag": "Same ai_tag (AI Ajanları / OpenAI / Google / Anthropic / Meta / xAI / Genel)",
        "category": "AI Agents / New Model / Product & Strategy / Tool / Research",
        "topics": ["Short Topic 1", "Short Topic 2"],
        "importance": 9,
        "title": "News title",
        "summary": "2-3 sentences clear summary",
        "simple_summary": "Exactly 2 super simple, jargon-free sentences anyone can understand",
        "why_it_matters": "Why it matters in 1 clear sentence (Required)",
        "for_whom": "Who is this for? (Required, e.g. Developers, Founders, Students, Companies)",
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
- "ai_tag" KESİNLİKLE şu 7 değerden biri olmalı: "AI Ajanları", "OpenAI", "Google", "Anthropic", "Meta", "xAI", "Genel".
- Yapay zeka ajanları, otonom ajanlar, ajan araçları ve ajan platformlarıyla ilgili her habere mutlaka "AI Ajanları" etiketi ver.
- Her haberde "why_it_matters" ve "for_whom" alanları KESİNLİKLE dolu olsun.
- "url" alanına yukarıdaki listeden gerçek linki birebir yaz, asla link uydurma.
"""
    report = call_gemini_json(client, candidate_models, prompt)
    for lang in ("tr", "en"):
        if lang in report and "news" in report[lang]:
            report[lang]["news"] = [normalize_item(n, lang) for n in report[lang]["news"]]
    return report

def backfill_old_reports(client, candidate_models, reports):
    """Eski günlerin haberlerindeki eksik 'for_whom'/'why_it_matters' alanlarını doldurur ve 'Genel' etiketlerini düzeltir."""
    needs_ai = []
    for r_idx, rep in enumerate(reports):
        for lang in ("tr", "en"):
            news_list = rep.get(lang, {}).get("news", [])
            for n_idx, item in enumerate(news_list):
                if not item.get("for_whom") or not item.get("why_it_matters") or item.get("ai_tag") in (None, "", "Genel"):
                    needs_ai.append({
                        "key": f"{r_idx}:{lang}:{n_idx}",
                        "lang": lang,
                        "title": item.get("title", ""),
                        "summary": item.get("summary", "")[:220],
                        "current_tag": item.get("ai_tag", "Genel")
                    })

    if needs_ai:
        print(f"Eski raporlarda güncellenecek {len(needs_ai)} kayıt bulundu, Gemini ile zenginleştiriliyor...")
        # Tek seferde en fazla 40 kaydı hızlıca güncelle
        batch = needs_ai[:40]
        bf_prompt = f"""
Aşağıdaki yapay zeka haberlerini incele ve her biri için şu 3 alanı doldur:
1. "ai_tag": KESİNLİKLE şu 7 değerden biri olmalı: "AI Ajanları", "OpenAI", "Google", "Anthropic", "Meta", "xAI", "Genel". (Ajanlar/otonom araçlarla ilgiliyse mutlaka "AI Ajanları" yap; mümkünse "Genel" bırakma.)
2. "for_whom": Haberin diline göre (tr ise Türkçe, en ise İngilizce) 2-4 hedef kitle yaz (ör: "Geliştiriciler, Girişimciler, Öğrenciler" veya "Developers, Founders, Companies").
3. "why_it_matters": Haberin diline göre 1 kısa cümlelik önem açıklaması.

Haberler:
{json.dumps(batch, ensure_ascii=False)}

Sadece şu JSON formatında yanıt ver:
{{
  "updates": {{
    "KEY_BURAYA": {{"ai_tag": "...", "for_whom": "...", "why_it_matters": "..."}}
  }}
}}
"""
        try:
            res = call_gemini_json(client, candidate_models, bf_prompt)
            updates = res.get("updates", {})
            for key, vals in updates.items():
                r_idx, lang, n_idx = key.split(":")
                target = reports[int(r_idx)][lang]["news"][int(n_idx)]
                if vals.get("ai_tag") in VALID_TAGS:
                    target["ai_tag"] = vals["ai_tag"]
                if vals.get("for_whom"):
                    target["for_whom"] = vals["for_whom"]
                if not target.get("why_it_matters") and vals.get("why_it_matters"):
                    target["why_it_matters"] = vals["why_it_matters"]
        except Exception as e:
            print(f"Eski rapor AI güncellemesi atlandı, yerel kural kullanılacak: {e}")

    # Hiçbir eski haberde boş alan kalmaması için kesin normalizasyon
    for rep in reports:
        for lang in ("tr", "en"):
            if lang in rep and "news" in rep[lang]:
                rep[lang]["news"] = [normalize_item(n, lang) for n in rep[lang]["news"]]
    return reports

def main():
    tr_tz = timezone(timedelta(hours=3))
    today_str = datetime.now(tr_tz).strftime("%Y-%m-%d")

    articles = fetch_articles()
    if not articles:
        raise RuntimeError("Hiç haber çekilemedi.")

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    candidate_models = get_candidate_models(client)
    print(f"Denenebilecek modeller: {candidate_models}")

    report = generate_report(client, candidate_models, articles, today_str)

    data_file = "data.json"
    if os.path.exists(data_file):
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"updated_at": today_str, "reports": []}

    old_reports = [r for r in data.get("reports", []) if r.get("date") != today_str]
    old_reports = backfill_old_reports(client, candidate_models, old_reports)

    reports = [report] + old_reports
    data["updated_at"] = today_str
    data["reports"] = reports[:30]

    with open(data_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"{today_str} raporu ve eski kayıt güncellemeleri başarıyla tamamlandı!")

if __name__ == "__main__":
    main()
