# ARUL AI — Private Checkpoint Storage (Cloudflare R2)

இந்த வழிகாட்டி ARUL AI-ன் approved model Checkpoint ZIP-களை Render-ன் தற்காலிக disk-ல் அல்லாமல், தனிப்பட்ட S3-compatible object bucket-ல் சேமிக்கிறது. Bucket-ஐ public ஆக்க வேண்டாம்.

## செலவு / Free tier

Cloudflare R2 Standard-க்கு மாதத்திற்கு 10 GB-month storage, 1 million Class A requests, 10 million Class B requests, மற்றும் internet egress இலவசமாக வழங்கப்படுகிறது. Free allowance-ஐ மீறினால் கட்டணம் வரலாம். 2027-01-02 அன்று புதிய pay-as-you-go Standard storage விலை $0.0185/GB-month; R2-ன் தற்போதைய pricing பக்கத்தை மீண்டும் சரிபார்க்கவும். Infrequent Access class-ஐ தேர்வு செய்ய வேண்டாம்; அதற்கு இந்த free tier பொருந்தாது.

## 1. Cloudflare R2 bucket உருவாக்குதல்

1. Cloudflare account-ல் உள்நுழைக.
2. **Storage & databases → R2 → Overview** செல்லவும்.
3. **Create bucket** தேர்வு செய்து, \`arul-ai-checkpoints\` போன்ற தனிப்பட்ட பெயர் கொடுக்கவும்.
4. Storage class **Standard** தேர்வு செய்யவும்.
5. Bucket public access / public development URL / custom domain ஆகியவற்றை இயக்க வேண்டாம்.

## 2. Bucket-க்கு மட்டும் அனுமதி உள்ள API credentials

1. R2 Overview-ல் **Manage R2 API Tokens** தேர்வு செய்யவும்.
2. **Create Account API token** அல்லது **Create User API token** தேர்வு செய்யவும்.
3. Permission: **Object Read & Write**.
4. Resource scope: **Apply to specific buckets only** → இப்போது உருவாக்கிய ARUL bucket மட்டும்.
5. Token உருவாக்கியவுடன் காட்டப்படும் **Access Key ID**, **Secret Access Key** இரண்டையும் பாதுகாப்பாக சேமிக்கவும். Secret மீண்டும் காட்டப்படாமல் இருக்கலாம்.
6. R2 S3 endpoint-ஐ பதிவு செய்யவும்: \`https://<ACCOUNT_ID>.r2.cloudflarestorage.com\`.

## 3. Render-ல் அமைக்க வேண்டிய Environment Variables

Render Dashboard → \`arul-ai-runtime\` → **Environment** → **Add Environment Variable**. ஏற்கனவே உள்ள variables-ஐ அழிக்க வேண்டாம். கீழே உள்ள ஆறு values-ஐ சேர்க்கவும்:

| Key | Value |
|---|---|
| \`ARUL_OBJECT_STORAGE_ENDPOINT\` | Cloudflare காட்டிய R2 S3 endpoint |
| \`ARUL_OBJECT_STORAGE_BUCKET\` | உருவாக்கிய bucket பெயர் |
| \`ARUL_OBJECT_STORAGE_ACCESS_KEY_ID\` | R2 Access Key ID |
| \`ARUL_OBJECT_STORAGE_SECRET_ACCESS_KEY\` | R2 Secret Access Key |
| \`ARUL_OBJECT_STORAGE_REGION\` | \`auto\` |
| \`ARUL_GPU_WORKER_TOKEN\` | தனியாக உருவாக்கிய வலுவான worker secret |

\`ARUL_GPU_WORKER_TOKEN\` அதே மதிப்புடன் Kaggle Notebook → Add-ons → Secrets-ல் சேர்க்கப்பட வேண்டும். அதன் பெயரும் \`ARUL_GPU_WORKER_TOKEN\` ஆகவே இருக்க வேண்டும். இதை \`ARUL_RUNTIME_TOKEN\`-க்கு மாற்றாகப் பயன்படுத்த வேண்டாம்.

**முக்கியம்:** எந்த API key, Secret Access Key, worker token-ஐயும் Chat, GitHub code, notebook cell, அல்லது public issue-ல் ஒட்ட வேண்டாம். Render/Kaggle Secret அமைப்புகளில் மட்டும் உள்ளிடவும்.

## 4. சரிபார்ப்பு

1. Render deploy முடிந்ததும் ARUL Chat-ல் runtime token கொண்டு இணைக்கவும்.
2. Checkpoint storage status endpoint-ஐ Runtime API-யில் authenticated-ஆகப் பார்க்க வேண்டும்: \`GET /v1/checkpoints/storage/status\`.
3. Storage \`configured: true\` என வந்தாலும் bucket எழுத/படிக்க முடிகிறது என்று மட்டும் அர்த்தமில்லை. உண்மையான upload மற்றும் download test வெற்றிபெற வேண்டும்.
4. Kaggle-ல் worker secret அமைத்து, முதலில் குறைந்த அளவிலான approved checkpoint bundle மூலம் upload → list → download → SHA-256 validation முழு சுற்றையும் சோதிக்கவும்.

## 5. பாதுகாப்பு

- Bucket-ஐ public ஆக்க வேண்டாம்.
- Token-ஐ குறிப்பிட்ட bucket-க்கு மட்டும் கட்டுப்படுத்தவும்.
- Checkpoint ZIP-கள் manifest, model architecture, step, checkpoint SHA-256, tokenizer SHA-256 ஆகியவற்றைச் சரிபார்த்த பிறகே ஏற்கப்படும்.
- Approved Checkpoint-கள் மட்டுமே continuation-க்கு பயன்படுத்தப்படும்; தோல்வியுற்ற candidate பழைய approved model-ஐ மாற்றக்கூடாது.
- Free allowance-ஐ மீறினால் கட்டணம் வரலாம்; Cloudflare Dashboard-ல் usage/billing alert அமைக்கவும்.

இந்த அமைப்பு உருவாக்கப்பட்ட code-ஐ மட்டுமே விவரிக்கிறது. Cloudflare account/bucket உருவாக்கம், secrets அமைத்தல், உண்மையான object upload/download test ஆகியவை கணக்கு உரிமையாளர் செய்ய வேண்டியவை.
