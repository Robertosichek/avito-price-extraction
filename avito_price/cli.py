"""Командная строка.

Запуск (из корня репозитория):
    python run.py --data data --out answer.csv        # обучение на train+val, ответ для test
    python run.py --data data --eval                  # обучение на train, оценка макро-F1 на val
    python run.py --data data --cv                    # out-of-fold оценка на train+val
    python run.py --data data --nn off ...            # без нейросети (быстро, без torch)
"""
import argparse
import os

import numpy as np
import pandas as pd

from . import model, nn_char
from .config import VERTS
from .features import build_candidates
from .model import macro_f1, pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='.', help='папка с train.csv, val.csv, test.csv')
    ap.add_argument('--out', default='answer.csv')
    ap.add_argument('--cv', action='store_true', help='OOF-оценка на train+val')
    ap.add_argument('--eval', action='store_true', help='обучить на train и оценить на val (без записи ответа)')
    ap.add_argument('--nn', default='torch', choices=['torch', 'dummy', 'off'], help='нейросетевая стадия')
    ap.add_argument('--nn-epochs', type=int, default=5, help='эпох на фолд')
    ap.add_argument('--nn-seeds', type=int, default=2, help='число сидов сети (усредняются)')
    a = ap.parse_args()
    nn_char.configure(a.nn, a.nn_epochs, a.nn_seeds)
    read = lambda n: pd.read_csv(os.path.join(a.data, n), dtype=str, keep_default_na=False)
    tr = read('train.csv')
    va_path = os.path.join(a.data, 'val.csv')
    va = read('val.csv') if os.path.exists(va_path) else None

    if a.cv:
        both = pd.concat([tr, va], ignore_index=True)
        _, thr, oof = pipeline(both, build_candidates(both), [])
        sc, per = macro_f1(both, oof)
        print('CV(train+val) macro-F1 %.4f' % sc, {k: round(x, 4) for k, x in per.items()})
        from sklearn.metrics import roc_auc_score, log_loss
        d_, c_ = model.LAST['dtr'], model.LAST['c_tr']
        tg_ = dict(zip(both.chat_id, both.target)); vt_ = dict(zip(both.chat_id, both.vertical))
        d_['tg'] = d_.chat_id.map(tg_); d_['v'] = d_.chat_id.map(vt_)
        cov_ = set(c_[c_.y == 1].chat_id)
        sel = d_[(d_.tg != 'NONE') & d_.chat_id.isin(cov_)]
        top1 = {v: float((sel[sel.v == v].top_text == sel[sel.v == v].tg).mean()) for v in VERTS}
        auc = {v: roc_auc_score(d_[d_.v == v].y, d_[d_.v == v].p) for v in VERTS}
        ll = log_loss(d_.y, d_.p.clip(1e-4, 1 - 1e-4))
        print('top1|covered', {k: round(x, 4) for k, x in top1.items()}, 'mean %.4f' % np.mean(list(top1.values())))
        print('stage2 AUC  ', {k: round(x, 4) for k, x in auc.items()}, 'mean %.4f' % np.mean(list(auc.values())), 'logloss %.4f' % ll)
        return

    if a.eval:
        assert va is not None, 'нужен val.csv'
        (pv,), thr, _ = pipeline(tr, build_candidates(tr), [build_candidates(va)])
        sc, per = macro_f1(va, pv)
        print('thresholds', {k: round(float(x), 2) for k, x in thr.items()})
        print('VAL macro-F1 %.4f' % sc, {k: round(x, 4) for k, x in per.items()})
        return

    te = read('test.csv')
    both = pd.concat([tr, va], ignore_index=True) if va is not None else tr
    (pt,), thr, _ = pipeline(both, build_candidates(both), [build_candidates(te)])
    print('thresholds', {k: round(float(x), 2) for k, x in thr.items()})
    ans = pd.DataFrame({'chat_id': te.chat_id, 'target_price': [pt.get(c, 'NONE') for c in te.chat_id]})
    ans.to_csv(a.out, index=False, encoding='utf-8')
    print('saved', a.out, len(ans), 'NONE share %.3f' % (ans.target_price == 'NONE').mean())


if __name__ == '__main__':
    main()
