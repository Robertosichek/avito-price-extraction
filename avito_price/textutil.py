"""Общие текстовые утилиты: маскирование плейсхолдеров, токенизация, разбор числового значения цены."""
import re


TAG = re.compile(r'<[A-Za-z_]+(?:-#\d+)?>|\\u[0-9A-Fa-f]{4}|\\n')


def mask(t):
    """Маскируем плейсхолдеры <PERSON_NAME-#0> и юникод-эскейпы пробелами (длина сохраняется)."""
    return TAG.sub(lambda m: ' ' * len(m.group(0)), t)


WORD = re.compile(r'[^\W_]+|[₽?!.,:;()\-/+]', re.U)
NUMRE = re.compile(r'\d')
MUL3 = ('к', 'k', 'т', 'тыс', 'тысяч', 'тр', 'тысячи', 'тыщ', 'тыща', 'тыщу', 'тысячу', 'тысяча', 'тч', 'тыч', 'тысч',
        'тис', 'тисяч', 'кк')
MUL6 = ('млн', 'мил', 'миллион', 'миллиона', 'миллионов', 'мл', 'м', 'лям', 'лямов', 'ляма', 'милион', 'лимона',
        'мильон')


def toks(s):
    return [NUMRE.sub('9', w.lower()) for w in WORD.findall(mask(s))]


def shape(txt):
    return re.sub(r'\d+', '9', txt.lower())


def parse_value(txt):
    """Числовое значение кандидата (с учётом к/тыс/млн); (None, 0), если числа нет."""
    t = txt.lower().replace(' ', ' ').replace(' ', ' ')
    m = re.match(r'\s*(\d+(?:[ .,]\s?\d+)*)', t)
    if not m:
        return None, 0
    num = m.group(1)
    rest = t[m.end():]
    mult = 1
    for w in re.findall(r'[^\W\d_]+', rest):
        if w in MUL6:
            mult = 10 ** 6
            break
        if w in MUL3:
            mult = 10 ** 3
            break
    n2 = re.sub(r'\s', '', num)
    try:
        if re.fullmatch(r'\d{1,3}([.,]\d{3})+', n2):
            v = float(re.sub(r'[.,]', '', n2))
        else:
            parts = re.split(r'[.,]', n2)
            if len(parts) == 2:
                v = float(parts[0] + '.' + parts[1])
            elif len(parts) > 2:
                v = float(''.join(parts))
            else:
                v = float(n2)
    except ValueError:
        return None, 0
    return v * mult, mult
