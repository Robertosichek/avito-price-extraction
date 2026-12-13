"""Нейросетевая стадия (PyTorch): посимвольная сеть (embedding -> Conv1d -> BiGRU -> пулинг -> MLP)
по контексту кандидата. Режимы: torch | dummy (логрегрессия по char-n-граммам, для проверки обвязки) | off."""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .textutil import NUMRE


NN_BACKEND = 'torch'   # 'torch' | 'dummy' (быстрая заглушка для проверки обвязки) | 'off'
NN_EPOCHS = 3          # эпох на фолд
NN_SEEDS = 1           # число сидов (усредняются)
NN_BATCH = 256
NN_LR = 3e-3
NN_WIN = 80            # символов контекста слева/справа от кандидата
NN_PREV = 100          # символов предыдущей реплики
NN_CAND_MAX = 60
NN_THREADS = 2
OPEN_CH, CLOSE_CH, SEP_CH = '«', '»', '¶'
_TAGNAME = re.compile(r'<([A-Za-z_]+)(?:-#\d+)?>')
_TAGCH = {}


def _tag_to_char(t):
    """<PERSON_NAME-#0> -> один символ из приватной области Unicode (по имени тега)."""
    def f(m):
        k = m.group(1)
        if k not in _TAGCH:
            _TAGCH[k] = chr(0xE000 + len(_TAGCH))
        return _TAGCH[k]
    t = _TAGNAME.sub(f, t)
    t = t.replace('\\n', ' ').replace('\n', ' ').replace(OPEN_CH, '"').replace(CLOSE_CH, '"')
    return NUMRE.sub('9', t.lower())


def make_nnctx(prev_text, text, s, e):
    """Строка для сети: [пред. реплика] ¶ [слева] « кандидат » [справа]."""
    prev = _tag_to_char(prev_text)[-NN_PREV:] if prev_text else ''
    left = _tag_to_char(text[max(0, s - NN_WIN):s])
    cand = _tag_to_char(text[s:e])[:NN_CAND_MAX]
    right = _tag_to_char(text[e:e + NN_WIN])
    return prev + SEP_CH + left + OPEN_CH + cand + CLOSE_CH + right


def _build_vocab(texts, min_count=3):
    from collections import Counter
    cnt = Counter(ch for t in texts for ch in t)
    chars = [ch for ch, c in cnt.most_common() if c >= min_count and ch not in (OPEN_CH, CLOSE_CH)]
    # 0 = pad, 1 = unk, 2 = «, 3 = »
    vocab = {OPEN_CH: 2, CLOSE_CH: 3}
    for ch in chars:
        vocab[ch] = len(vocab) + 2
    return vocab


def _encode(texts, vocab, maxlen=360):
    out = []
    for t in texts:
        ids = [vocab.get(ch, 1) for ch in t[:maxlen]]
        out.append(np.array(ids, dtype=np.int64))
    return out


def _torch_fit_predict(texts_tr, y_tr, texts_list, seed):
    import torch
    import torch.nn as nn
    torch.set_num_threads(NN_THREADS)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    vocab = _build_vocab(texts_tr)
    V = max(vocab.values()) + 1
    seq_tr = _encode(texts_tr, vocab)
    y = np.asarray(y_tr, dtype=np.float32)

    def pad(seqs, idx):
        L = max(len(seqs[i]) for i in idx)
        x = np.zeros((len(idx), max(L, 1)), dtype=np.int64)
        for r, i in enumerate(idx):
            x[r, :len(seqs[i])] = seqs[i]
        return torch.from_numpy(x)

    class CharNet(nn.Module):
        def __init__(self, V, emb=48, hid=64, drop=0.2):
            super().__init__()
            self.emb = nn.Embedding(V, emb, padding_idx=0)
            self.conv = nn.Conv1d(emb, 96, kernel_size=5, padding=2)
            self.gru = nn.GRU(96, hid, batch_first=True, bidirectional=True)
            self.drop = nn.Dropout(drop)
            self.head = nn.Sequential(nn.Linear(8 * hid, 96), nn.ReLU(), nn.Dropout(drop), nn.Linear(96, 1))

        def forward(self, x):
            B = x.shape[0]
            m = (x != 0).unsqueeze(-1)                                   # B,L,1
            h = self.emb(x)                                              # B,L,E
            h = torch.relu(self.conv(h.transpose(1, 2))).transpose(1, 2)  # B,L,96
            h, _ = self.gru(self.drop(h))                                # B,L,2H
            mx = h.masked_fill(~m, -1e4).max(dim=1).values
            mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
            ar = torch.arange(B)
            op = (x == 2).float().argmax(dim=1)                          # позиция «
            cl = (x == 3).float().argmax(dim=1)                          # позиция »
            z = torch.cat([mx, mean, h[ar, op], h[ar, cl]], dim=1)
            return self.head(self.drop(z)).squeeze(-1)

    def predict(model, seqs):
        model.eval()
        order = np.argsort([len(q) for q in seqs])
        res = np.zeros(len(seqs), dtype=np.float32)
        with torch.no_grad():
            for k in range(0, len(order), 512):
                idx = order[k:k + 512]
                res[idx] = torch.sigmoid(model(pad(seqs, idx))).numpy()
        return res

    model = CharNet(V)
    n = len(seq_tr)
    steps_per_epoch = (n + NN_BATCH - 1) // NN_BATCH
    opt = torch.optim.AdamW(model.parameters(), lr=NN_LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=NN_LR, total_steps=NN_EPOCHS * steps_per_epoch + 5)
    lossf = nn.BCEWithLogitsLoss()
    lens = np.array([len(q) for q in seq_tr])
    for ep in range(NN_EPOCHS):
        model.train()
        # батчи из похожих по длине примеров (быстрее на CPU), порядок батчей случайный
        perm = rng.permutation(n)
        chunks = [perm[i:i + NN_BATCH * 20] for i in range(0, n, NN_BATCH * 20)]
        batches = []
        for ch in chunks:
            ch = ch[np.argsort(lens[ch])]
            batches += [ch[i:i + NN_BATCH] for i in range(0, len(ch), NN_BATCH)]
        rng.shuffle(batches)
        for idx in batches:
            opt.zero_grad()
            loss = lossf(model(pad(seq_tr, idx)), torch.from_numpy(y[idx]))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return [predict(model, _encode(t, vocab)) for t in texts_list]


def _dummy_fit_predict(texts_tr, y_tr, texts_list, seed):
    """Заглушка с тем же интерфейсом (логрегрессия по char-n-граммам): только для проверки обвязки."""
    vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), min_df=3, sublinear_tf=True, max_features=200000)
    m = LogisticRegression(C=3.0, max_iter=300, solver='liblinear').fit(vec.fit_transform(texts_tr), y_tr)
    return [m.predict_proba(vec.transform(t))[:, 1] for t in texts_list]


def nn_fit_predict(texts_tr, y_tr, texts_list):
    """Обучить на texts_tr и вернуть вероятности для каждого списка из texts_list (усреднение по сидам)."""
    fn = _torch_fit_predict if NN_BACKEND == 'torch' else _dummy_fit_predict
    outs = None
    for sd in range(NN_SEEDS):
        r = fn(list(texts_tr), y_tr, [list(t) for t in texts_list], sd)
        outs = r if outs is None else [a + b for a, b in zip(outs, r)]
    return [o / NN_SEEDS for o in outs]


def configure(backend=None, epochs=None, seeds=None):
    """Задать режим и параметры сети (вызывается из командной строки)."""
    global NN_BACKEND, NN_EPOCHS, NN_SEEDS
    if backend is not None:
        NN_BACKEND = backend
    if epochs is not None:
        NN_EPOCHS = epochs
    if seeds is not None:
        NN_SEEDS = seeds
