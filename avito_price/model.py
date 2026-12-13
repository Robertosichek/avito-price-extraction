"""Модель: стадия 1a (логрегрессия по контексту), диалоговая модель «есть цена», стадия 1b (бэггинг бустингов),
стадия 2 (вероятность, что лучший кандидат диалога верен), пороги по вертикалям. Всё out-of-fold."""
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold

from . import nn_char
from .config import BAG, CNG, HP1, HP2, LRC, MAXF, VERTS
from .features import DOCS, DOCS_RAW
from .textutil import NUMRE

LAST = {}  # результаты последнего pipeline() (для диагностики в режиме --cv)


NUMF = ['isnum', 'val', 'logv', 'mult', 'hassuf', 'nchar', 'ndig', 'is_word', 'bpos', 'bpos_rev', 'nbuyer', 'nmsgs',
        'msglen', 'relpos', 'is_seller_text', 'prev_is_seller', 'nsell', 'ratio_prev', 'ratio_max', 'has_prev_seller',
        'vert', 'ncands_msg', 'ncand', 'nnum', 'rank_val', 'is_maxval', 'rel_to_max', 'same_val_cnt',
        'same_val_seller', 'eq_prev_seller', 'lt_prev_seller', 'gt_prev_seller', 'num_idx', 'num_idx_rev', 'nspans',
        'seller_after', 'n_seller_msgs_after',
        'hint', 'nval', 'nlogv', 'scaled', 'nratio_prev', 'nratio_max', 'same_nval_seller', 'eq_prev_seller_n',
        'lt_prev_seller_n', 'gt_prev_seller_n', 'rank_nval', 'is_maxnval', 'rel_to_maxn', 'same_nval_cnt']


class Bag:
    """Усреднение нескольких HistGradientBoosting с разными seed и подвыборкой признаков."""

    def __init__(self, factory):
        self.factory = factory

    def fit(self, X, y):
        self.ms = [self.factory(k).fit(X, y) for k in range(BAG)]
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.ms], axis=0)


def _hgb(hp):
    return Bag(lambda k: HistGradientBoostingClassifier(
        max_iter=int(hp[0]), learning_rate=hp[1], max_leaf_nodes=int(hp[2]), min_samples_leaf=int(hp[3]),
        l2_regularization=hp[4], max_features=MAXF, random_state=k))


def hgb1():
    return _hgb(HP1)


def hgb2():
    return _hgb(HP2)


def dialog_table(c):
    """Одна строка на диалог: лучший кандидат и агрегаты по скорам."""
    rows = []
    for cid, d in c.sort_values('sc', ascending=False).groupby('chat_id', sort=False):
        d = d.reset_index(drop=True)
        t1 = d.iloc[0]
        rows.append(dict(
            chat_id=cid, top_text=t1.text, s1=t1.sc, s2=d.iloc[1]['sc'] if len(d) > 1 else 0.0, ssum=d.sc.sum(),
            same=d[d.text == t1.text]['sc'].sum(), n=len(d), lr1=t1.lr, vert=t1.vert, isnum=t1.isnum,
            is_word=t1.is_word, hassuf=t1.hassuf, logv=t1.logv, bpos_rev=t1.bpos_rev, nbuyer=t1.nbuyer,
            nmsgs=t1.nmsgs, ratio_prev=t1.ratio_prev, ratio_max=t1.ratio_max, rank_val=t1.rank_val,
            is_maxval=t1.is_maxval, nnum=t1.nnum, is_seller_text=t1.is_seller_text,
            same_val_seller=t1.same_val_seller, eq_prev_seller=t1.eq_prev_seller, lt_prev_seller=t1.lt_prev_seller,
            num_idx_rev=t1.num_idx_rev, n_seller_msgs_after=t1.n_seller_msgs_after, nsell=t1.nsell,
            doc=t1.doc, nspans=t1.nspans, nratio_prev=t1.nratio_prev, nratio_max=t1.nratio_max,
            rank_nval=t1.rank_nval,
            is_maxnval=t1.is_maxnval, eq_prev_seller_n=t1.eq_prev_seller_n, lt_prev_seller_n=t1.lt_prev_seller_n,
            same_nval_seller=t1.same_nval_seller, scaled=t1.scaled, hint=t1.hint,
            nn=(t1.nn if 'nn' in t1.index else 0.0), nn_max=(d.nn.max() if 'nn' in d.columns else 0.0)))
    return pd.DataFrame(rows)


def pipeline(df_tr, c_tr, apply_tables):
    """Обучение на df_tr и предсказание для каждой таблицы кандидатов из apply_tables."""
    tgt = dict(zip(df_tr.chat_id, df_tr.target))
    c_tr = c_tr.copy().reset_index(drop=True)
    c_tr['y'] = [int(t == tgt[c]) for c, t in zip(c_tr.chat_id, c_tr.text)]
    apply = [a.copy().reset_index(drop=True) for a in apply_tables]
    # ---- диалоговая модель "в диалоге есть цена покупателя" (out-of-fold) ----
    # tf-idf слов (1-2 граммы, реплики покупателя и продавца раздельно) + char-n-граммы реплик покупателя
    doc_of = lambda cid: DOCS[cid][0] + ' ' + DOCS[cid][1]
    raw_b = lambda cid: NUMRE.sub('9', DOCS_RAW[cid][:1200].lower())
    ids = list(dict.fromkeys(c_tr.chat_id))
    vecd = TfidfVectorizer(token_pattern=r'\S+', lowercase=False, min_df=3, ngram_range=(1, 2),
                           sublinear_tf=True, max_features=300000)
    vecdc = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=5, sublinear_tf=True, max_features=300000)
    Xd = hstack([vecd.fit_transform([doc_of(c) for c in ids]), vecdc.fit_transform([raw_b(c) for c in ids])]).tocsr()
    yd = np.array([int(tgt[c] != 'NONE') for c in ids])
    mkd = lambda: LogisticRegression(C=1.0, max_iter=300, solver='liblinear')
    oofd = np.zeros(len(ids))
    for tri, vai in KFold(n_splits=5, shuffle=True, random_state=0).split(Xd):
        oofd[vai] = mkd().fit(Xd[tri], yd[tri]).predict_proba(Xd[vai])[:, 1]
    doc_full = mkd().fit(Xd, yd)
    c_tr['doc'] = c_tr.chat_id.map(dict(zip(ids, oofd)))
    doc_map_apply = {}
    for a in apply:
        aids = list(dict.fromkeys(a.chat_id))
        pr = []
        if aids:
            Xa_ = hstack([vecd.transform([doc_of(c) for c in aids]), vecdc.transform([raw_b(c) for c in aids])]).tocsr()
            pr = doc_full.predict_proba(Xa_)[:, 1]
        m_ = dict(zip(aids, pr))
        a['doc'] = a.chat_id.map(m_)
        doc_map_apply[id(a)] = m_
    folds = list(GroupKFold(n_splits=5).split(c_tr, c_tr.y, c_tr.chat_id))

    vec = TfidfVectorizer(token_pattern=r'\S+', lowercase=False, min_df=2, sublinear_tf=True, binary=True)
    X = vec.fit_transform(c_tr.tokens)
    vec_c = TfidfVectorizer(analyzer='char', ngram_range=(2, CNG), min_df=3, sublinear_tf=True, max_features=400000)
    X = hstack([X, vec_c.fit_transform(c_tr.ctx)]).tocsr()  # + char-n-граммы контекста
    mk = lambda: LogisticRegression(C=LRC, max_iter=400, solver='liblinear')
    oof = np.zeros(len(c_tr))
    for tri, vai in folds:
        oof[vai] = mk().fit(X[tri], c_tr.y.values[tri]).predict_proba(X[vai])[:, 1]
    lr_full = mk().fit(X, c_tr.y.values)
    c_tr['lr'] = oof
    for a in apply:
        Xa = hstack([vec.transform(a.tokens), vec_c.transform(a.ctx)]).tocsr()
        a['lr'] = lr_full.predict_proba(Xa)[:, 1]

    if nn_char.NN_BACKEND != 'off':
        # out-of-fold скор нейросети по тем же фолдам, что и у логистической регрессии
        ctx_all = c_tr.nnctx.tolist()
        yv = c_tr.y.values
        oof_nn = np.zeros(len(c_tr))
        for k, (tri, vai) in enumerate(folds):
            print('  NN fold %d/%d' % (k + 1, len(folds)), flush=True)
            oof_nn[vai] = nn_char.nn_fit_predict([ctx_all[i] for i in tri], yv[tri], [[ctx_all[i] for i in vai]])[0]
        print('  NN full fit', flush=True)
        full_out = nn_char.nn_fit_predict(ctx_all, yv, [a.nnctx.tolist() for a in apply])
        c_tr['nn'] = oof_nn
        for a, pr in zip(apply, full_out):
            a['nn'] = pr
    f1b = NUMF + ['lr', 'doc'] + (['nn'] if nn_char.NN_BACKEND != 'off' else [])
    oofb = np.zeros(len(c_tr))
    for tri, vai in folds:
        oofb[vai] = hgb1().fit(c_tr.loc[tri, f1b], c_tr.y.values[tri]).predict_proba(c_tr.loc[vai, f1b])[:, 1]
    b_full = hgb1().fit(c_tr[f1b], c_tr.y.values)
    c_tr['sc'] = oofb
    for a in apply:
        a['sc'] = b_full.predict_proba(a[f1b])[:, 1]

    dtr = dialog_table(c_tr)
    dtr['y'] = [int(t == tgt[c]) for c, t in zip(dtr.chat_id, dtr.top_text)]
    df_cols = [c for c in dtr.columns if c not in ('chat_id', 'top_text', 'y')]
    oofp = np.zeros(len(dtr))
    for tri, vai in GroupKFold(n_splits=5).split(dtr, dtr.y, dtr.chat_id):
        oofp[vai] = hgb2().fit(dtr.loc[tri, df_cols], dtr.y.values[tri]).predict_proba(dtr.loc[vai, df_cols])[:, 1]
    d_full = hgb2().fit(dtr[df_cols], dtr.y.values)
    dtr['p'] = oofp

    # порог по вертикали: максимум F1 = 2C/(P+T) на out-of-fold
    thr = {}
    for vi, v in enumerate(VERTS):
        sub = dtr[dtr.vert == vi]
        T = sum(1 for c in df_tr.chat_id[df_tr.vertical == v] if tgt[c] != 'NONE')
        grid = np.arange(0.10, 0.85, 0.01)
        fs = []
        for th in grid:
            P = C = 0
            for t, p, c in zip(sub.top_text, sub.p, sub.chat_id):
                if p > th:
                    P += 1
                    C += (t == tgt[c])
            fs.append(2 * C / (P + T))
        thr[v] = float(grid[int(np.argmax(fs))])

    outs = []
    for a in apply:
        dd = dialog_table(a)
        dd['doc'] = dd.chat_id.map(doc_map_apply[id(a)])
        dd['p'] = d_full.predict_proba(dd[df_cols])[:, 1]
        outs.append({c: (t if p > thr[VERTS[vi]] else 'NONE')
                     for c, t, p, vi in zip(dd.chat_id, dd.top_text, dd.p, dd.vert)})
    LAST.update(dtr=dtr, c_tr=c_tr)
    oofpred = {c: (t if p > thr[VERTS[vi]] else 'NONE') for c, t, p, vi in zip(dtr.chat_id, dtr.top_text, dtr.p, dtr.vert)}
    return outs, thr, oofpred


def macro_f1(df, pred):
    res = {}
    for v in VERTS:
        P = T = C = 0
        for cid, vert, t in zip(df.chat_id, df.vertical, df.target):
            if vert != v:
                continue
            p = pred.get(cid, 'NONE')
            T += t != 'NONE'
            P += p != 'NONE'
            C += (t != 'NONE' and p != 'NONE' and t == p)
        res[v] = 2 * C / (P + T) if P + T else 0.0
    return float(np.mean(list(res.values()))), res
