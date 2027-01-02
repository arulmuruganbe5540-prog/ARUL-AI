# ARUL AI — தனிப்பட்ட Checkpoint நிரந்தரச் சேமிப்பு

இந்த வசதி **approved v17 continuation ZIP**-ஐ மட்டும் private S3-compatible object storage-ல் சேமிக்கிறது. Kaggle notebook தானாக upload முயற்சிக்கும்; storage அமைக்கப்படவில்லை என்றால் Kaggle-ல் உருவான ZIP அழிக்கப்படாது, அங்கேயே இருக்கும்.

## பாதுகாப்பு விதிகள்

- Bucket/container கட்டாயம் **Private** ஆக இருக்க வேண்டும். Public access / public website access / anonymous read எதையும் இயக்க வேண்டாம்.
- Runtime-க்கு மட்டும் Object Storage Access Key மற்றும் Secret Key வழங்கவும். GitHub, Kaggle notebook source, chat அல்லது browser JavaScript-ல் அவற்றை எழுத வேண்டாம்.
- Kaggle notebook upload செய்ய `ARUL_GPU_WORKER_TOKEN` Kaggle Secret தேவை. இதே token Render-ல் ஏற்கனவே அமைக்கப்படவில்லை என்றால் அதை தனியாக அமைக்க வேண்டும்; `ARUL_RUNTIME_TOKEN`-ஐ இதற்குப் பயன்படுத்த வேண்டாம்.
- API upload endpoint இந்த worker token-ஐச் சரிபார்க்கிறது; browser listing/download மட்டும் `ARUL_RUNTIME_TOKEN` மூலம் பாதுகாக்கப்படுகிறது.
- Upload ஏற்கும் முன் ZIP-இன் manifest, v17 architecture, step ≥ 4900, checkpoint SHA-256, tokenizer SHA-256, training metrics step ஆகியவை சரிபார்க்கப்படும்.
- Candidate / தோல்வியடைந்த round / தவறான fingerprint ZIP ஏற்கப்படாது.
- Storage endpoint HTTPS ஆக இருக்க வேண்டும்.

## Object Storage அமைப்பு

உங்கள் விருப்பமான S3-compatible provider-ல் தனிப்பட்ட bucket உருவாக்கி இந்த Environment Variables-ஐ Render Dashboard → `arul-ai-runtime` → Environment-ல் அமைக்கவும்:

| Key | பொருள் |
|---|---|
| `ARUL_OBJECT_STORAGE_ENDPOINT` | Provider வழங்கும் HTTPS S3 endpoint |
| `ARUL_OBJECT_STORAGE_BUCKET` | Private bucket பெயர் |
| `ARUL_OBJECT_STORAGE_ACCESS_KEY_ID` | Access key ID |
| `ARUL_OBJECT_STORAGE_SECRET_ACCESS_KEY` | Secret access key |
| `ARUL_OBJECT_STORAGE_REGION` | Provider region; தேவையெனில் `auto` |

Provider-ன் dashboard-ல் bucket-ஐ private ஆக வைத்திருங்கள்; public read அல்லது public ACL கொடுக்க வேண்டாம். இந்த அமைப்பில் access keys மட்டும் server environment-ல் இருக்கும்.

## API

- `GET /v1/checkpoints/storage/status` — storage configuration நிலை (Runtime token).
- `POST /v1/checkpoints/approved` — approved ZIP upload (GPU Worker token; Kaggle notebook இதை அழைக்கும்).
- `GET /v1/checkpoints/approved` — சேமித்த ZIP பட்டியல் (Runtime token).
- `GET /v1/checkpoints/approved/{object_id}/download` — தனிப்பட்ட ZIP download (Runtime token).

## Kaggle தானியங்கி upload

Training notebook ஒவ்வொரு quality-gate வெற்றிக்குப் பிறகும் உருவாக்கும் approved ZIP-ஐ Render API-க்கு upload செய்ய முயலும். Kaggle Secret `ARUL_GPU_WORKER_TOKEN` இல்லையோ, storage configuration முடிக்கப்படவில்லையோ, இணைய இணைப்பு தோல்வியோ என்றால் local ZIP பாதுகாக்கப்பட்டு காரணம் log-ல் காட்டப்படும்.

## முக்கிய வரம்பு

இந்த PR சேமிப்பு API மற்றும் Kaggle upload integration-ஐ உருவாக்குகிறது. இது எந்த cloud bucket-ஐயும் தானாக உருவாக்காது; provider credentials-ஐயும் உருவாக்காது. Environment Variables சேர்க்கப்பட்டு Render deploy ஆன பிறகு மட்டுமே `configured: true` வரும். அதுவரை நிரந்தர சேமிப்பு இயங்குகிறது என்று கருத வேண்டாம். இது Kaggle Notebook-ஐ தானாக schedule செய்யாது; schedule-ஐ தனியாக அமைக்க வேண்டும்.
