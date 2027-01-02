# ARUL AI — தானியங்கி Kaggle பயிற்சி அட்டவணை

இந்த workflow வாரத்திற்கு ஒருமுறை தானாக ARUL-ன் **தனிப்பட்ட Kaggle Notebook**-ஐ GPU-யில் இயக்கத் தயாராக உள்ளது. அட்டவணை: திங்கள் அதிகாலை 1:30 IST (ஞாயிறு 20:00 UTC). Manual `workflow_dispatch` இயக்கமும் உள்ளது.

## பாதுகாப்பாக இயங்கும் விதம்

- GitHub Actions-ல் `KAGGLE_API_TOKEN` Secret தேவை. Kaggle அதிகாரப்பூர்வ CLI இதை ஆதரிக்கிறது.
- `kernel-metadata.json`-ல் notebook ID, private visibility, GPU, internet, code file ஆகியவை முன்கூட்டியே சரிபார்க்கப்படும்.
- `dataset_sources` காலியாக இருந்தால் workflow நிறுத்தப்படும். UI-ல் மட்டும் இணைக்கப்பட்ட dataset-ஐ CLI push தவறுதலாக நீக்காமல் இருக்க இந்த gate உள்ளது.
- ஒரு நேரத்தில் ஒரு Kaggle training run மட்டுமே அனுமதிக்கப்படும்.
- Kaggle CLI notebook-ஐ push செய்த பிறகு அதை run செய்கிறது; workflow முடிவு நிலையைப் பார்த்த பிறகே வெற்றி எனக் கருதும்.
- Kaggle GPU quota கிடைக்காவிட்டால் Kaggle தன் வரம்புகளின்படி run-ஐ நிராகரிக்கலாம். GPU கிடைப்பது உறுதி செய்யப்பட்டதல்ல.

## ஒருமுறை செய்ய வேண்டிய account அமைப்பு

1. Kaggle → Settings → API பகுதியில் புதிய API token உருவாக்கவும்.
2. GitHub → ARUL-AI repository → Settings → Secrets and variables → Actions → New repository secret.
3. Name: `KAGGLE_API_TOKEN`; Value: Kaggle வழங்கிய token. அதை GitHub Secret-ல் மட்டும் சேமிக்கவும்; Chat-ல் பகிர வேண்டாம்.
4. GitHub → Settings → Secrets and variables → Actions → Variables → New repository variable.
5. Name: `ARUL_KAGGLE_SCHEDULE_ENABLED`; Value: `true`.
6. `kaggle/kernel-metadata.json`-இன் `dataset_sources` பட்டியலில் அனுமதியுள்ள corpus மற்றும் held-out QA/retention test datasets-இன் சரியான Kaggle slugs சேர்க்கப்பட வேண்டும். இப்போது அந்தப் பட்டியல் காலியாக இருப்பதால் preflight தானாக run-ஐத் தடுத்து நிறுத்தும்.
7. Kaggle Notebook Add-ons → Secrets-ல் `ARUL_GPU_WORKER_TOKEN` இருக்க வேண்டும். இது Render-ல் அதே பெயரில் அமைக்கப்பட்ட worker token-உடன் பொருந்த வேண்டும். இது Kaggle CLI token-இலிருந்து வேறுபட்டது.

## தொடர்ச்சியான Checkpoint

Notebook முதலில் Render-ன் `/v1/checkpoints/approved/latest` endpoint-இலிருந்து முந்தைய தேர்ச்சி பெற்ற Checkpoint-ஐப் பெற முயலும். அது கிடைக்காவிட்டால் இணைக்கப்பட்ட அசல் v17 ZIP-ஐப் பயன்படுத்தும். ஒவ்வொரு quality gate-ஐத் தாண்டிய சுற்றுக்குப் பிறகு புதிய approved ZIP private storage-க்கு upload செய்யப்படும். பழைய approved Checkpoint தோல்வியுற்ற candidate-ஆல் மாற்றப்படாது.

## தற்போது தானாக இயங்காதவை

இந்த workflow மற்றும் தொடர்ச்சியான resume code தயாராக இருந்தாலும், Kaggle dataset slugs, GitHub `KAGGLE_API_TOKEN`, schedule-enable variable, Kaggle/Render `ARUL_GPU_WORKER_TOKEN`, மற்றும் Render private object-storage credentials அமைக்கப்படும்வரை schedule run செய்யப்படாது. இவற்றை Chat-ல் அனுப்ப வேண்டாம். உண்மையான GPU training முடிந்ததாகவோ, model quality மேம்பட்டதாகவோ இந்த code மட்டும் நிரூபிக்காது.
