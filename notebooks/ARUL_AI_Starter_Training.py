# ARUL AI Starter Training — Kaggle-compatible Python cell script
# Open/import this .py file in Kaggle; cells are marked with # %% separators.

# %% [markdown]
# # ARUL AI — சொந்த Tokenizer + Transformer பயிற்சி
# 
# இந்த Notebook, ARUL திட்டத்தின் சொந்த Byte-BPE Tokenizer மற்றும் random initialization-இல் தொடங்கும் Transformer-ஐப் பயன்படுத்துகிறது. வெளிப்புற pretrained model அல்லது AI API பயன்படுத்தப்படாது.
# 
# **முக்கியம்:** முதலில் சிறிய சோதனை அளவுருக்கள். 54 வாக்கிய seed தரவு உண்மையான உதவியாளர் பயிற்சிக்குப் போதாது. உங்கள் உரிமையுள்ள பெரிய தமிழ் corpus அவசியம். GPU கிடைப்பது Kaggle quota/availability-ஐப் பொறுத்தது; இலவச GPU உறுதி இல்லை.

# %% [markdown]
# ## 1. சூழல் மற்றும் GPU

# %%
import os, sys, subprocess, torch
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
else:
    print('CPU mode — சோதனைக்கு மட்டும் ஏற்றது; பெரிய பயிற்சி மெதுவாக இருக்கும்.')

# %% [markdown]
# ## 2. ARUL AI GitHub source பெறுதல்

# %%
REPO = '/kaggle/working/ARUL-AI'
if not os.path.isdir(REPO):
    subprocess.run(['git', 'clone', 'https://github.com/arulmuruganbe5540-prog/ARUL-AI.git', REPO], check=True)
else:
    subprocess.run(['git', '-C', REPO, 'pull', '--ff-only'], check=True)
os.chdir(REPO)
print('Project:', os.getcwd())
for path in ['backend/tokenizer.py', 'backend/train_from_scratch.py', 'backend/generate.py']:
    assert os.path.isfile(path), f'Missing project file: {path}'
print('Tokenizer, trainer, generator: ready')

# %% [markdown]
# ## 3. Tokenizer சோதனை (பயிற்சி அல்ல)

# %%
sys.path.insert(0, os.path.join(REPO, 'backend'))
from tokenizer import ARULTokenizer
sample = 'வணக்கம்! ARUL AI — தமிழ் 🚀'
tok = ARULTokenizer.train(sample, vocab_size=280, min_frequency=1)
ids = tok.encode(sample)
assert tok.decode(ids) == sample
print('Round-trip OK')
print('Vocabulary:', len(tok.tokens), '| Token IDs:', len(ids))

# %% [markdown]
# ## 3A. Project Unit Tests
# இந்தச் சோதனைகள் Tokenizer மற்றும் generation helper-ஐச் சரிபார்க்கும். இது முழு Model Training சோதனை அல்ல.

# %%
subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'backend/tests', '-v'], check=True)

# %% [markdown]
# ## 4. உங்கள் உரிமையுள்ள தமிழ் Corpus இணைக்கவும்

# %%
from pathlib import Path
input_root = Path('/kaggle/input')
corpus_files = list(input_root.rglob('tamil_corpus.txt')) if input_root.exists() else []
if not corpus_files:
    raise FileNotFoundError('tamil_corpus.txt கிடைக்கவில்லை. Kaggle-ல் Add Input மூலம் உங்கள் உரிமையுள்ள UTF-8 corpus-ஐ இணைக்கவும்.')
source = corpus_files[0]
target = Path(REPO) / 'data' / 'tamil_corpus.txt'
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(source.read_bytes())
corpus_text = target.read_text(encoding='utf-8')
assert corpus_text.strip() and '\x00' not in corpus_text
print('Corpus:', source)
print('Characters:', len(corpus_text))
print('Tamil codepoints:', sum('\u0B80' <= c <= '\u0BFF' for c in corpus_text))
print('Non-empty lines:', sum(bool(line.strip()) for line in corpus_text.splitlines()))

# %% [markdown]
# ## 5. குறுகிய Pipeline Training
# 
# முதல் சோதனைக்கான அளவுருக்கள் மட்டுமே. பெரிய தரவு இல்லாமல் அதிக steps இயக்க வேண்டாம். SEQ_LEN-ஐ விட குறைந்த token கொண்ட corpus இருந்தால் பயிற்சி நிற்கும்.

# %%
STEPS = 20
BATCH_SIZE = 4
SEQ_LEN = 64
VOCAB_SIZE = 320
OUT = 'models/arul-tiny'
command = [sys.executable, 'backend/train_from_scratch.py', '--data', 'data/tamil_corpus.txt', '--out', OUT, '--steps', str(STEPS), '--batch-size', str(BATCH_SIZE), '--seq-len', str(SEQ_LEN), '--save-every', '10', '--tokenizer-vocab-size', str(VOCAB_SIZE), '--tokenizer-min-frequency', '2']
print('Running:', ' '.join(command))
subprocess.run(command, check=True)

# %% [markdown]
# ## 6. பயிற்சி பெற்ற Checkpoint மூலம் உரை உருவாக்குதல்
# 
# மிகச் சிறிய பயிற்சியில் வெளியீடு அர்த்தமற்றதாக இருக்கலாம். இது ChatGPT அளவிலான assistant அல்ல.

# %%
prompt = 'வணக்கம். ARUL AI என்பது'
subprocess.run([sys.executable, 'backend/generate.py', '--checkpoint', 'models/arul-tiny/latest.pt', '--prompt', prompt, '--max-new-tokens', '60', '--device', 'auto'], check=True)

# %% [markdown]
# ## 7. Checkpoint மற்றும் Tokenizer கோப்புகளைப் பாதுகாத்தல்
# 
# Kaggle session முடிந்தால் /kaggle/working அழியலாம். கீழே உள்ள output-ஐ Notebook-இல் Save Version/Commit செய்யவும் அல்லது உங்கள் அனுமதிக்கப்பட்ட தனிப்பட்ட சேமிப்பிடத்திற்கு பதிவிறக்கவும். எந்த credentials-யும் Notebook-ல் எழுத வேண்டாம்.

# %%
from pathlib import Path
for p in [Path(OUT) / 'latest.pt', Path(OUT) / 'tokenizer.json', Path(OUT) / 'training.json']:
    print(p, 'exists:', p.is_file(), 'bytes:', p.stat().st_size if p.is_file() else 0)

# %% [markdown]
# ## நிலை மற்றும் வரம்புகள்
# 
# - Notebook code உருவாக்கப்பட்டுள்ளது; இங்கு Kaggle runtime-ல் இயக்கப்படவில்லை.
# - GPU கிடைப்பது உங்கள் Kaggle கணக்கு quota மற்றும் நேரடி availability-ஐப் பொறுத்தது.
# - seed corpus அல்லது குறைந்த அளவு text-ல் பயிற்சி செய்தால் தரமான தமிழ் AI கிடைக்காது.
# - Model weights முழுவதும் புதிதாக initialize செய்யப்படுகின்றன; வேறு நிறுவன pretrained weights இல்லை.
# - அடுத்த கட்டம்: தரவு அளவு/தரம், evaluation, training stability, inference API.
