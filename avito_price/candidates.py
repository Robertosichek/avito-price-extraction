"""Генерация кандидатов-цен в тексте одной реплики (число + суффикс, цепочки разрядов, диапазоны,
словесные числительные, сленг, составные суммы). Покрытие эталона ~98,7%."""
import re

from .textutil import mask


SUF_TOKENS = [
    '₽', 'р', 'т', 'млн', 'тыс', 'тысяч', 'к', 'рублей', 'тр', 'руб', 'мл', 'мил', 'м', 'тысячи', 'миллиона', 'миллион',
    'миллионов', 'ку', 'нал', 'тыщ', 'тыщи', 'тыща', 'тыщу', 'тысячу', 'тысяча', 'мес', 'рубль', 'месяц', 'кк', 'тыч',
    'рубля', 'лям', 'лямов', 'ляма', 'тысч', 'рэ', 'рт', 'k', 'тч', 'тысяче', 'лимона', 'милион', 'милиона', 'рубле',
    'штук', 'максимум', 'тис', 'тисяч', 'тыр', 'квадрат', 'дирхам', 'o', 'о', 'rub', 'руб', 'тысячь', 'мильон',
    'миллионов', '$', '€', 'долларов', 'доллар', 'usd', 'евро', 'eur',
]
SUF_TOKENS = sorted(set(SUF_TOKENS), key=lambda s: -len(s))
SEPCH = ' .,  '
NUM_CHAIN_SEP = re.compile(r"[ \u00a0\u202f.,'’:][ \t]?(?=\d)|[ \t]?[-–—][ \t]?(?=\d)")
START = re.compile(r'(?<!\d)\d')
LETTER = re.compile(r'[A-Za-zА-Яа-яЁёҳ]')

WORDNUM = ('один|одну|два|две|три|трех|трёх|четыре|пять|шесть|семь|восемь|девять|десять|десятку|'
           'одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|'
           'девятнадцать|двадцать|тридцать|сорок|пятьдесят|пятьсят|шестьдесят|семьдесят|восемьдесят|девяносто|'
           'сто|сотка|сотку|сотню|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|'
           'полтинник|полтора|полторы|пол|полмиллиона|тысячу|тысяча|тыщу|тыща|тысяч|тысячи|'
           'миллион|миллиона|миллионов|мильон|милион|милиона|лимон|лям|лямов|ляма|косарь|косаря|пару|двестиписят|'
           'трёхсот|трехсот|единичку|тыс')
WORD_RE = re.compile(r'(?<![А-Яа-яЁёA-Za-z])(?:' + WORDNUM + r')(?:[ ]+(?:' + WORDNUM + r'|рублей|руб|т|р|млн|мил|мл))*(?![А-Яа-яЁё])',
                     re.I)


def _suffix_ends(m, pos, depth=0):
    """Все позиции конца, достижимые добавлением суффиксов (с разделителями) после pos."""
    ends = set()
    if depth >= 3:
        return ends
    for gap in range(0, 3):
        st = pos + gap
        if gap and (m[pos:st].strip(SEPCH) != ''):
            break
        if st >= len(m):
            break
        low = m[st:st + 12].lower()
        for tok in SUF_TOKENS:
            if low.startswith(tok):
                e = st + len(tok)
                if e < len(m) and LETTER.match(m[e]) and tok not in ('₽', '$', '€'):
                    continue
                ends.add(e)
                if e < len(m) and m[e] == '.':  # варианты "т." / "тыс." / "р."
                    ends.add(e + 1)
                ends |= _suffix_ends(m, e, depth + 1)
                if e < len(m) and m[e] == '.':
                    ends |= _suffix_ends(m, e + 1, depth + 1)
    return ends


MILW = {'млн', 'мил', 'миллион', 'миллиона', 'миллионов', 'лям', 'лямов', 'ляма', 'мл', 'милион', 'лимон', 'мильон', 'м'}
_NUMSTART = re.compile(r'[ \u00a0]?\d+')


def _extend_compound(m, out):
    """'4млн 900 т', 'лям 150', 'Миллион 700': сумма с миллионами и продолжением."""
    add = set()
    for (s, e) in out:
        words = re.findall(r'[^\W\d_]+', m[s:e].lower())
        if not words or words[-1] not in MILW:
            continue
        mm = _NUMSTART.match(m, e)
        if mm:
            e2 = mm.end()
            add.add((s, e2))
            for e3 in _suffix_ends(m, e2):
                add.add((s, e3))
    return add


def gen_in_text(t):
    """Кандидаты одной реплики: список (start, end, text)."""
    m = mask(t)
    out = set()
    for st in START.finditer(m):
        s = st.start()
        j = s
        while j < len(m) and m[j].isdigit():
            j += 1
        num_ends = {j}
        cur = j
        while True:  # цепочки "1 000 000", "45.000", "60-80"
            sm = NUM_CHAIN_SEP.match(m, cur)
            if not sm:
                break
            k = sm.end()
            while k < len(m) and m[k].isdigit():
                k += 1
            num_ends.add(k)
            cur = k
            if len(num_ends) > 6:
                break
        for e in num_ends:
            out.add((s, e))
            for e2 in _suffix_ends(m, e):
                out.add((s, e2))
    for wm in WORD_RE.finditer(m):
        out.add((wm.start(), wm.end()))
        for w in re.finditer(r'[А-Яа-яЁё]+', wm.group(0)):
            out.add((wm.start() + w.start(), wm.start() + w.end()))
    out |= _extend_compound(m, out)
    res = []
    for s, e in out:
        txt = t[s:e].strip()
        if txt:
            res.append((s, e, txt))
    return sorted(res)
