"""Three ways to classify a 30-second clip.

1. Hand-made features + SVM: per-clip mean and spread of MFCCs, chroma, spectral shape,
   zero-crossing rate, loudness and tempo (106 numbers). C chosen on the validation part.
2. CNN on log-mel spectrograms, trained from scratch on 3-second crops; a clip's prediction is
   the average over its ten crops. The epoch is chosen on the validation part.
3. CLAP (laion/clap-htsat-unfused), a model pretrained to match audio with text descriptions:
   a) zero-shot: compare the clip with the sentence "This is a <genre> song." for each genre,
      no training at all;
   b) its audio embedding + logistic regression trained on the training part.
   Note: CLAP's pretraining data includes music with genre words in the captions, so it has
   seen the *concept* of genres, though not these clips.
"""

import numpy as np

SR = 22050


def load(path, sr=SR, seconds=30.0):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True, duration=seconds)
    n = int(sr * seconds)
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def handmade(y, sr=SR):
    import librosa
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    feats = [librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S ** 2, sr=sr)), n_mfcc=20),
             librosa.feature.chroma_stft(S=S, sr=sr),
             librosa.feature.spectral_centroid(S=S, sr=sr), librosa.feature.spectral_bandwidth(S=S, sr=sr),
             librosa.feature.spectral_rolloff(S=S, sr=sr), librosa.feature.spectral_contrast(S=S, sr=sr),
             librosa.feature.zero_crossing_rate(y, hop_length=512), librosa.feature.rms(S=S)]
    m = np.concatenate(feats, 0)
    tempo = librosa.feature.tempo(y=y, sr=sr)[0]
    d = librosa.feature.delta(feats[0])
    return np.concatenate([m.mean(1), m.std(1), d.std(1), [tempo]]).astype(np.float32)


def log_mel(y, sr=SR):
    import librosa
    s = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=96)
    return librosa.power_to_db(s, top_db=80).astype(np.float32)          # (96, 1292) for 30 s


def fit_svm(Xtr, ytr, Xva, yva):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    best = None
    for C in [0.3, 1, 3, 10, 30, 100]:
        m = make_pipeline(StandardScaler(), SVC(C=C, gamma="scale")).fit(Xtr, ytr)
        acc = (m.predict(Xva) == yva).mean()
        if best is None or acc > best[0]:
            best = (acc, C, m)
    return best[2], {"C": best[1], "valid_acc": round(float(best[0]), 4)}


def fit_logreg(Xtr, ytr, Xva, yva):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    best = None
    for C in [0.01, 0.03, 0.1, 0.3, 1, 3]:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xtr, ytr)
        acc = (m.predict(Xva) == yva).mean()
        if best is None or acc > best[0]:
            best = (acc, C, m)
    return best[2], {"C": best[1], "valid_acc": round(float(best[0]), 4)}


# ------------------------------------------------------------------- CNN
CROP = 129   # frames ~= 3 s


def make_cnn(n=10):
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(128, n))


def _crops(mel, n=10):
    starts = np.linspace(0, mel.shape[-1] - CROP, n).astype(int)
    return np.stack([mel[..., s:s + CROP] for s in starts])


def cnn_predict_proba(model, mels, norm, device):
    import torch
    mu, sd = norm
    out = []
    with torch.no_grad():
        for m in mels:
            x = torch.tensor((_crops(m) - mu) / sd).unsqueeze(1).to(device)
            out.append(torch.softmax(model(x), 1).mean(0).cpu().numpy())
    return np.stack(out)


def train_cnn(mtr, ytr, mva, yva, device, epochs=60, lr=1e-3, bs=32, seed=0, log=print):
    """Random 3-second crops each step; keeps the weights of the epoch with the best
    validation accuracy (clip level, averaged over ten crops)."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = float(mtr.mean()), float(mtr.std())
    model = make_cnn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    steps_per_epoch = 4 * ((len(mtr) + bs - 1) // bs)        # four random crops per clip per epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_epoch)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    best = (-1, None, 0)
    for ep in range(epochs):
        model.train()
        for _ in range(steps_per_epoch):
            idx = rng.integers(0, len(mtr), bs)
            starts = rng.integers(0, mtr.shape[-1] - CROP, bs)
            xb = np.stack([mtr[i][:, s:s + CROP] for i, s in zip(idx, starts)])
            xb = torch.tensor((xb - mu) / sd).unsqueeze(1).to(device)
            loss = loss_fn(model(xb), torch.tensor(ytr[idx]).to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        acc = float((cnn_predict_proba(model, mva, (mu, sd), device).argmax(1) == yva).mean())
        if acc > best[0]:
            best = (acc, {k: v.detach().clone() for k, v in model.state_dict().items()}, ep + 1)
        if (ep + 1) % 10 == 0:
            log({"epoch": ep + 1, "valid_acc": round(acc, 4)})
    model.load_state_dict(best[1])
    model.eval()
    return model, (mu, sd), {"best_epoch": best[2], "valid_acc": round(best[0], 4)}


# ------------------------------------------------------------------- CLAP
class Clap:
    def __init__(self, device):
        from transformers import ClapModel, ClapProcessor
        self.p = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
        self.m = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(device).eval()
        self.device = device

    def audio_embed(self, waves_48k, window=10.0):
        """Mean of the normalised embeddings of three 10-second windows per 30-second clip."""
        import torch
        out = []
        with torch.no_grad():
            for w in waves_48k:
                n = int(48000 * window)
                parts = [w[i:i + n] for i in range(0, len(w) - n + 1, n)] or [w]
                inp = self.p(audio=parts, sampling_rate=48000, return_tensors="pt").to(self.device)
                e = _embeds(self.m.get_audio_features(**inp))
                e = torch.nn.functional.normalize(e, dim=-1).mean(0)
                out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.stack(out)

    def text_embed(self, texts):
        import torch
        with torch.no_grad():
            inp = self.p(text=texts, return_tensors="pt", padding=True).to(self.device)
            e = _embeds(self.m.get_text_features(**inp))
            return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def _embeds(out):
    """transformers 4 returns the projected embedding tensor; transformers 5 returns an output
    object whose pooler_output is that same projected embedding."""
    return out if hasattr(out, "norm") else out.pooler_output
