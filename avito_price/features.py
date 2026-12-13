"""Признаки кандидатов: контекст (токены, char-окно), числовые признаки относительно цены продавца,
ранги среди сумм диалога, нормализация масштаба по «тыс/к/млн»."""
import json
import math
import re

import pandas as pd

from . import nn_char
from .candidates import gen_in_text
from .config import CTXW, VERTS
from .textutil import NUMRE, mask, parse_value, shape, toks

DOCS = {}       # chat_id -> (токены покупателя, токены продавца) для диалоговой модели
DOCS_RAW = {}   # chat_id -> склеенный текст реплик покупателя


def dialog_candidates(chat_id, vertical, payload):
    msgs = json.loads(payload)
    n = len(msgs)
    buyer_idx = [i for i, m in enumerate(msgs) if not m['side']]
    seller_vals, seller_texts, seller_nvals = [], set(), []
    cands_all = [gen_in_text(m['text']) for m in msgs]
    mults = []
    for cs_ in cands_all:
        for _, _, txt in cs_:
            if re.match(r'\s*\d', txt):
                v_, mu_ = parse_value(txt)
                if v_ is not None and mu_ > 1:
                    mults.append(mu_)
    hint = max(set(mults), key=mults.count) if mults else 1

    def nrm(v, mu):
        if mu == 1 and hint > 1 and v < 1000 and v * hint <= 1e9:
            return v * hint
        return v

    for i, m in enumerate(msgs):
        if m['side']:
            for s, e, txt in cands_all[i]:
                v, mu = parse_value(txt) if re.match(r'\s*\d', txt) else (None, 0)
                if v is not None:
                    seller_vals.append((i, v))
                    seller_nvals.append((i, nrm(v, mu)))
                seller_texts.add(txt)
    DOCS_RAW[chat_id] = ' | '.join(mask(m['text']) for m in msgs if not m['side'])
    DOCS[chat_id] = (' '.join('B_' + w for m in msgs if not m['side'] for w in toks(m['text'])[:60])[:6000],
                     ' '.join('S_' + w for m in msgs if m['side'] for w in toks(m['text'])[:60])[:6000])
    rows = []
    for bi, i in enumerate(buyer_idx):
        text = msgs[i]['text']
        cs = cands_all[i]
        prev = msgs[i - 1] if i > 0 else None
        prev_seller = [v for (j, v) in seller_vals if j < i]
        prev_seller_n = [v for (j, v) in seller_nvals if j < i]
        for s, e, txt in cs:
            left = toks(text[max(0, s - 60):s])[-6:]
            right = toks(text[e:e + 60])[:6]
            lc, rc = text[max(0, s - 1):s], text[e:e + 1]
            tokens = []
            for k in range(1, 4):
                tokens.append('L%d:%s' % (k, left[-k] if len(left) >= k else '^'))
                tokens.append('R%d:%s' % (k, right[k - 1] if len(right) >= k else '$'))
            if len(left) >= 2:
                tokens.append('L12:%s_%s' % (left[-2], left[-1]))
            if len(right) >= 2:
                tokens.append('R12:%s_%s' % (right[0], right[1]))
            tokens += ['LB:' + w for w in left]
            tokens += ['RB:' + w for w in right]
            tokens.append('LC:' + (lc if lc.strip() else '_'))
            tokens.append('RC:' + (rc if rc.strip() else '_'))
            ctxs = NUMRE.sub('9', mask(text)[max(0, s - CTXW):s].lower()) + ' \u2316 ' + NUMRE.sub('9', txt.lower()) + ' \u2316 ' + NUMRE.sub('9', mask(text)[e:e + CTXW].lower())
            tokens.append('SH:' + shape(txt))
            tokens.append('V:' + vertical)
            tokens.append('VSH:%s|%s' % (vertical, shape(txt)))
            tokens.append('FIRSTMSG:%d' % (bi == 0))
            tokens.append('LASTMSG:%d' % (bi == len(buyer_idx) - 1))
            if prev is not None:
                tokens += [('PS:' if prev['side'] else 'PB:') + w for w in toks(prev['text'])[:30]]
            tokens += ['M:' + w for w in toks(text)[:40]]
            v, mult = parse_value(txt) if re.match(r'\s*\d', txt) else (None, 0)
            isnum = v is not None
            ps = prev_seller[-1] if prev_seller else None
            smax = max(prev_seller) if prev_seller else None
            nv = nrm(v, mult) if isnum else None
            psn = prev_seller_n[-1] if prev_seller_n else None
            smaxn = max(prev_seller_n) if prev_seller_n else None
            rows.append(dict(
                chat_id=chat_id, vertical=vertical, msg=i, bmsg=bi, s=s, e=e, text=txt, ctx=ctxs,
                nnctx=(nn_char.make_nnctx(prev['text'] if prev is not None else '', text, s, e) if nn_char.NN_BACKEND != 'off' else ''),
                tokens=' '.join(t.replace(' ', '_') for t in tokens),
                isnum=int(isnum), val=(v if isnum else -1.0), logv=(math.log10(v + 1) if isnum else -1.0),
                mult=mult, hassuf=int(isnum and bool(re.search(r'[^\W\d_]|₽', txt))), nchar=len(txt),
                ndig=len(re.findall(r'\d', txt)), is_word=int(not isnum),
                bpos=bi, bpos_rev=len(buyer_idx) - 1 - bi, nbuyer=len(buyer_idx), nmsgs=n,
                msglen=len(text), relpos=s / max(1, len(text)), is_seller_text=int(txt in seller_texts),
                prev_is_seller=int(prev['side']) if prev is not None else -1, nsell=len(seller_vals),
                ratio_prev=(v / ps if isnum and ps else -1.0), ratio_max=(v / smax if isnum and smax else -1.0),
                has_prev_seller=int(ps is not None), vert=VERTS.index(vertical), ncands_msg=len(cs),
                hint=hint, nval=(nv if isnum else -1.0), nlogv=(math.log10(nv + 1) if isnum else -1.0),
                scaled=int(isnum and nv != v),
                nratio_prev=(nv / psn if isnum and psn else -1.0), nratio_max=(nv / smaxn if isnum and smaxn else -1.0)))
    all_sv = [v for (_, v) in seller_vals]
    all_snv = [v for (_, v) in seller_nvals]
    spans = sorted({(r['msg'], r['s']) for r in rows if r['isnum']})
    pos = {sp: k for k, sp in enumerate(spans)}
    for r in rows:
        prev_sv = [v for (j, v) in seller_vals if j < r['msg']]
        lv = prev_sv[-1] if prev_sv else None
        r['same_val_seller'] = int(r['isnum'] and any(abs(r['val'] - x) < 1e-9 for x in all_sv))
        r['eq_prev_seller'] = int(r['isnum'] and lv is not None and abs(r['val'] - lv) < 1e-9)
        r['lt_prev_seller'] = int(r['isnum'] and lv is not None and r['val'] < lv)
        r['gt_prev_seller'] = int(r['isnum'] and lv is not None and r['val'] > lv)
        prev_snv = [v for (j, v) in seller_nvals if j < r['msg']]
        lvn = prev_snv[-1] if prev_snv else None
        r['same_nval_seller'] = int(r['isnum'] and any(abs(r['nval'] - x) < 1e-9 for x in all_snv))
        r['eq_prev_seller_n'] = int(r['isnum'] and lvn is not None and abs(r['nval'] - lvn) < 1e-9)
        r['lt_prev_seller_n'] = int(r['isnum'] and lvn is not None and r['nval'] < lvn)
        r['gt_prev_seller_n'] = int(r['isnum'] and lvn is not None and r['nval'] > lvn)
        r['num_idx'] = pos.get((r['msg'], r['s']), -1)
        r['num_idx_rev'] = (len(spans) - 1 - pos[(r['msg'], r['s'])]) if (r['msg'], r['s']) in pos else -1
        r['nspans'] = len(spans)
        r['seller_after'] = int(any(j > r['msg'] for (j, _) in seller_vals))
        r['n_seller_msgs_after'] = sum(1 for k in range(r['msg'] + 1, n) if msgs[k]['side'])
    nums = [r['val'] for r in rows if r['isnum']]
    nnums = [r['nval'] for r in rows if r['isnum']]
    for r in rows:
        r['ncand'] = len(rows)
        r['nnum'] = len(nums)
        if r['isnum'] and nnums:
            r['rank_nval'] = sum(1 for x in nnums if x > r['nval'])
            r['is_maxnval'] = int(r['nval'] == max(nnums))
            r['rel_to_maxn'] = r['nval'] / max(nnums) if max(nnums) else 0
            r['same_nval_cnt'] = sum(1 for x in nnums if x == r['nval'])
        else:
            r['rank_nval'], r['is_maxnval'], r['rel_to_maxn'], r['same_nval_cnt'] = -1, 0, -1, 0
        if r['isnum'] and nums:
            r['rank_val'] = sum(1 for x in nums if x > r['val'])
            r['is_maxval'] = int(r['val'] == max(nums))
            r['rel_to_max'] = r['val'] / max(nums) if max(nums) else 0
            r['same_val_cnt'] = sum(1 for x in nums if x == r['val'])
        else:
            r['rank_val'], r['is_maxval'], r['rel_to_max'], r['same_val_cnt'] = -1, 0, -1, 0
    return rows


def build_candidates(df):
    rows = []
    for r in df.itertuples():
        rows += dialog_candidates(r.chat_id, r.vertical, r.payload)
    c = pd.DataFrame(rows)
    c['chat_id'] = c['chat_id'].astype(str)
    return c
