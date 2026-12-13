#!/usr/bin/env python3
"""Проверка формата answer.csv перед отправкой на Stepik.

    python tools/check_answer.py --answer answer.csv --test data/test.csv

Проверяет: заголовок chat_id,target_price; одна строка на chat_id из test.csv (множество и порядок);
нет пустых значений; NONE написан заглавными; идентификаторы читаются как строки.
"""
import argparse
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answer', default='answer.csv')
    ap.add_argument('--test', default='data/test.csv')
    a = ap.parse_args()
    ans = pd.read_csv(a.answer, dtype=str, keep_default_na=False, encoding='utf-8')
    test = pd.read_csv(a.test, dtype=str, keep_default_na=False, encoding='utf-8')
    errors = []
    if list(ans.columns) != ['chat_id', 'target_price']:
        errors.append('заголовок: %s' % list(ans.columns))
    if len(ans) != len(test):
        errors.append('строк %d, ожидалось %d' % (len(ans), len(test)))
    if ans.chat_id.nunique() != len(ans):
        errors.append('повторяющиеся chat_id')
    if set(ans.chat_id) != set(test.chat_id):
        errors.append('множество chat_id не совпадает с test.csv')
    elif list(ans.chat_id) != list(test.chat_id):
        errors.append('порядок chat_id отличается от test.csv (не критично, но лучше сохранить)')
    empty = int((ans.target_price.str.strip() == '').sum())
    if empty:
        errors.append('пустых значений: %d' % empty)
    bad_none = int((ans.target_price.str.lower() == 'none').sum() - (ans.target_price == 'NONE').sum())
    if bad_none:
        errors.append('NONE не заглавными: %d' % bad_none)
    print('строк: %d, доля NONE: %.3f' % (len(ans), (ans.target_price == 'NONE').mean()))
    if errors:
        print('ПРОБЛЕМЫ:\n  ' + '\n  '.join(errors))
        sys.exit(1)
    print('OK: формат корректен')


if __name__ == '__main__':
    main()
