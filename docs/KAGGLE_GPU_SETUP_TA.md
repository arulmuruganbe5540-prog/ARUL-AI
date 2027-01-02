# ARUL AI — Kaggle GPU இணைப்பு (தமிழ் வழிகாட்டி)

இந்த வழிகாட்டி ARUL-ன் சொந்த v17 checkpoint-ஐ Kaggle GPU-வில் இயக்குவதற்கானது. இது வெளிப்புற AI API அல்லது pretrained model பயன்படுத்தாது.

## முதலில் தெரிந்திருக்க வேண்டியது

- Render Runtime Token: ARUL Chat இணையதளத்திலிருந்து Runtime-ஐ அணுகப் பயன்படும். இது ஏற்கனவே உள்ள `ARUL_RUNTIME_TOKEN`.
- GPU Worker Token: தனிப்பட்ட Kaggle Notebook மட்டுமே Render-ன் GPU வேலை வரிசையை அணுகப் பயன்படும் புதிய ரகசியம். இதை GitHub கோப்பிலோ Chat message-லோ எழுதக்கூடாது.
- இரண்டுக்கும் ஒரே token பயன்படுத்தக்கூடாது.
- Kaggle GPU Notebook இயங்கும் நேரத்தில் மட்டுமே GPU பதில் கிடைக்கும். Notebook நிறுத்தப்பட்டால் Worker offline ஆகும்.

## A. Render-ல் Worker Secret சேர்க்கவும்

1. Render Dashboard-ல் `arul-ai-runtime` சேவையைத் திறக்கவும்.
2. **Environment** பகுதியைத் திறக்கவும்.
3. புதிய Environment Variable சேர்க்கவும்:
   - Key: `ARUL_GPU_WORKER_TOKEN`
   - Value: password manager உருவாக்கும் குறைந்தது 32 எழுத்துகள் கொண்ட வலுவான random secret.
4. Save செய்யவும். Render புதிய deploy-ஐ தொடங்கும் வரை காத்திருக்கவும்.

**முக்கியம்:** ஏற்கனவே உள்ள `ARUL_RUNTIME_TOKEN` அல்லது `ARUL_ALLOWED_ORIGINS`-ஐ மாற்றவோ அழிக்கவோ வேண்டாம்.

## B. அதே Secret-ஐ Kaggle-ல் சேர்க்கவும்

1. உங்கள் தனிப்பட்ட ARUL Kaggle Notebook-ஐத் திறக்கவும்.
2. Add-ons → Secrets → Add New Secret என்பதைத் திறக்கவும்.
3. Name: `ARUL_GPU_WORKER_TOKEN`
4. Value: Render-ல் சேர்த்த அதே secret.
5. Notebook-க்கு அந்த Secret-ஐ அணுக அனுமதி கொடுக்கவும்.

Secret-ஐ Notebook code cell-ல் நேரடியாக எழுத வேண்டாம்.

## C. v17 Checkpoint இணைக்கவும்

1. Kaggle Notebook-ல் **Add Input** என்பதைத் தேர்ந்தெடுக்கவும்.
2. தனிப்பட்ட Kaggle Dataset-ஆக பதிவேற்றிய `arul_v17_chat.zip`-ஐ இணைக்கவும்.
3. ZIP-க்குள் `latest.pt` மற்றும் `tokenizer.json` இரண்டும் இருக்க வேண்டும்.
4. ஒரே ஒரு ARUL v17 ZIP மட்டுமே Input-ல் பொருத்தவும். Checkpoint மற்றும் tokenizer fingerprint பொருந்தாவிட்டால் Worker தானாக நிறுத்தப்படும்.

## D. GPU Worker தொடங்கவும்

1. Notebook Settings-ல் GPU Accelerator தேர்ந்தெடுக்கவும் (கிடைத்தால்).
2. Notebook-இன் repository setup cell ஓடி `/kaggle/working/ARUL-AI` உருவாகியிருக்க வேண்டும்.
3. புதிய code cell-ல் கீழே உள்ள கட்டளையை இயக்கவும்:

```python
import subprocess, sys
subprocess.run(
    [sys.executable, "/kaggle/working/ARUL-AI/kaggle/gpu_inference_worker.py"],
    check=True,
)
```

4. `ARUL GPU worker ready` என்று வந்தால் Worker தொடங்கியுள்ளது.
5. Kaggle Notebook இயங்கிக்கொண்டிருக்கும்போது ARUL Chat-ல் கேள்வி அனுப்பவும்.

Worker அதிகபட்சம் 45 நிமிடங்கள் இயங்கி நிற்கும். மீண்டும் தொடங்க cell-ஐ மீண்டும் இயக்கவும்.

## E. சிக்கல் வந்தால்

- `GPU worker is not configured`: Render Environment-ல் `ARUL_GPU_WORKER_TOKEN` சேர்க்கப்படவில்லை அல்லது புதிய deploy முடியவில்லை.
- `Kaggle Secret ... missing`: Kaggle Secrets-ல் அதே பெயர்/value சேர்க்கப்படவில்லை.
- `Attach exactly one private ARUL v17 ZIP`: Input-ல் சரியான ZIP இணைக்கப்படவில்லை அல்லது ஒன்றுக்கு மேல் உள்ளது.
- `tokenizer fingerprint mismatch`: checkpoint மற்றும் tokenizer ஒரே v17 தொகுப்பிலிருந்து இல்லை.
- Chat இரண்டு நிமிடங்கள் காத்திருந்து நிறுத்தினால்: Kaggle cell இயங்குகிறதா, GPU கிடைக்கிறதா, Notebook session முடிந்துவிட்டதா எனச் சரிபார்க்கவும்.

## தனியுரிமை மற்றும் வரம்புகள்

- Prompt Render வழியாகவும், அதன்பின் செயலில் உள்ள Kaggle Notebook வழியாகவும் செல்கிறது.
- Render Free சேவையின் in-memory queue restart/sleep ஏற்பட்டால் காத்திருக்கும் jobs அழியலாம்.
- Kaggle Free GPU quota மற்றும் session நேரம் உறுதி செய்யப்பட்டவை அல்ல.
- Worker arbitrary Python/shell code ஏற்காது; prompt text மற்றும் வரையறுக்கப்பட்ட generation settings மட்டுமே ஏற்கும்.
- CI சோதனைகள் queue/API மற்றும் browser code-ஐச் சோதிக்கின்றன; உண்மையான Kaggle GPU inference இன்னும் தனியாகச் சோதிக்கப்பட வேண்டும்.
