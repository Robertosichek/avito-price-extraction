#!/usr/bin/env python3
"""Разбор ошибок на val (обучение на train, без нейросети — быстро) и «потолок» стадии выбора кандидата.

    python tools/error_analysis.py --data data

Печатает только агрегаты (счётчики и абстрактные шаблоны записи), текстов переписок не выводит.

1) Типы ошибок по вертикалям: пропуск (NONE вместо цены), лишняя цена, не та цена
   (с разбивкой: то же число в другой записи / верный кандидат был, но выбран другой / эталона нет среди кандидатов).
2) Потолок: какой F1 был бы у out-of-fold на train, если бы решение «цена или NONE» принималось идеально
   (берём лучшего кандидата ровно для тех диалогов, где цена есть) — сравнение с фактическим F1.
"""
import argparse
import os
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from avito_price import model, nn_char  # noqa: E402
from avito_price.config import VERTS  # noqa: E402
from avito_price.features import build_candidates  # noqa: E402
from avito_price.model import macro_f1, pipeline  # noqa: E402
from avito_price.textutil import parse_value, shape  # noqa: E402


def value_of(txt):
    import re
    if txt == 'NONE' or not re.match(r'\s*\d', txt):
        return None
    return parse_value(txt)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    nn_char.configure('off')
    read = lambda n: pd.read_csv(os.path.join(a.data, n), dtype=str, keep_default_na=False)
    tr, va = read('train.csv'), read('val.csv')
    cva = build_candidates(va)
    (pv,), thr, oof = pipeline(tr, build_candidates(tr), [cva])

    sc, per = macro_f1(va, pv)
    print('VAL (без нейросети) macro-F1 %.4f' % sc, {k: round(x, 4) for k, x in per.items()})
    print('пороги по вертикалям', {k: round(x, 2) for k, x in thr.items()})

    cand = {c: set(g.text) for c, g in cva.groupby('chat_id')}
    rows, notation = [], Counter()
    for cid, vert, t in zip(va.chat_id, va.vertical, va.target):
        p = pv.get(cid, 'NONE')
        if t != 'NONE' and p == t:
            kind = '1 верно'
        elif t != 'NONE' and p == 'NONE':
            kind = '2 пропуск: NONE вместо цены'
        elif t == 'NONE' and p != 'NONE':
            kind = '3 лишняя цена (цены нет)'
        elif t == 'NONE':
            kind = '0 верно NONE'
        else:
            vp, vt = value_of(p), value_of(t)
            if vp is not None and vt is not None and abs(vp - vt) < 1e-9:
                kind = '4a не та запись: число то же, написание другое'
                notation[(shape(p), shape(t))] += 1
            elif t in cand.get(cid, ()):
                kind = '4b не та цена: верный кандидат был, выбран другой'
            else:
                kind = '4c не та цена: эталона нет среди кандидатов'
        rows.append((vert, kind))
    tab = pd.crosstab(pd.Series([k for _, k in rows], name='тип'), pd.Series([v for v, _ in rows], name='вертикаль'))
    tab = tab[[v for v in VERTS if v in tab.columns]]
    print('\nТипы исходов на val (число диалогов):')
    print(tab.to_string())

    if notation:
        print('\nЧаще всего путаем записи одного и того же числа (цифры заменены на 9, пара «предсказано -> эталон»):')
        for (sp, st), n in notation.most_common(8):
            print('  %-14r -> %-14r %d' % (sp, st, n))

    # ---- потолок стадии выбора кандидата на out-of-fold train ----
    dtr = model.LAST['dtr']
    tgt = dict(zip(tr.chat_id, tr.target))
    print('\nOut-of-fold на train: фактический F1 и потолок при идеальном решении «цена или NONE»:')
    _, per_tr = macro_f1(tr, oof)
    ceil = {}
    for vi, v in enumerate(VERTS):
        T = int(((tr.vertical == v) & (tr.target != 'NONE')).sum())
        sub = dtr[dtr.vert == vi]
        C = sum(1 for c, t in zip(sub.chat_id, sub.top_text) if tgt[c] != 'NONE' and t == tgt[c])
        ceil[v] = C / T if T else 0.0
        print('  %-10s факт %.3f   потолок %.3f   (диалогов с ценой: %d, доля без цены: %.0f%%)' % (
            v, per_tr[v], ceil[v], T, 100 * (1 - T / max(1, int((tr.vertical == v).sum())))))
    print('  макро       факт %.3f   потолок %.3f' % (sum(per_tr.values()) / 4, sum(ceil.values()) / 4))


if __name__ == '__main__':
    main()
