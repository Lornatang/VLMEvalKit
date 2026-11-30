"""MMVet / MMVet_Hard / MM-Vet v2 with programmatic (rule-based) scoring.

Wrappers around the official classes: identical data / prompts, but evaluation
uses the rules in `vlmeval.dataset.utils.mmvet_prog`. Every round of
the MMVet RSI loop is scored by the same frozen rules, so numbers are
comparable across rounds.

Datasets (TSV symlinks in LMUData point at the official files):
    MMVet_Prog       -> MMVet.tsv       (218 items, v1)
    MMVet_Hard_Prog  -> MMVet_Hard.tsv  (218 items, hard/dynamic)
    MMVetV2_Prog     -> MMVetV2.tsv     (517 items, v2, 18-image sequences)
"""
import pandas as pd

from vlmeval.smp import dump, get_intermediate_file_path, load

from .image_vqa import MMVet
from .mmvet_v2 import MMVetV2
from .utils.mmvet_prog import CAPS, score_row, summarize


def _prog_evaluate(eval_file, tag=''):
    data = load(eval_file)
    cols = set(data.columns)
    cap_col = 'capability' if 'capability' in cols else 'category'
    recs = []
    for i in range(len(data)):
        it = data.iloc[i]
        cap = str(it[cap_col]) if cap_col in cols else ''
        q = str(it['question']) if 'question' in cols else ''
        gold = str(it['answer'])
        pred = str(it['prediction'])
        res = score_row(q, gold, pred, cap)
        recs.append(dict(
            index=it['index'],
            category=str(it['category']) if 'category' in cols else '',
            capability=cap,
            question=q,
            answer=gold,
            prediction=pred,
            acc=res['acc'],
            score=res['score'],
            recall=res['recall'] if res['recall'] is not None else '',
        ))
    frame = pd.DataFrame(recs)
    dump(frame, get_intermediate_file_path(eval_file, '_prog' + tag, 'xlsx'))

    overall, cap_table, cat_table = summarize(frame)
    rows = []
    for c in list(CAPS) + ['Overall']:
        if c == 'Overall':
            rows.append(dict(Category='Overall', tot=overall['N'],
                             Acc=round(overall['Overall_Acc'] * 100, 2),
                             Score=round(overall['Overall_Score'] * 100, 2)))
        elif c in cap_table:
            a, s, n = cap_table[c]
            rows.append(dict(Category=c, tot=n, Acc=round(a * 100, 2), Score=round(s * 100, 2)))
    score = pd.DataFrame(rows)
    dump(score, get_intermediate_file_path(eval_file, '_prog_score' + tag, 'csv'))

    rows2 = []
    for k, (a, s, n) in sorted(cat_table.items(), key=lambda kv: -kv[1][2]):
        rows2.append(dict(
            Category=k or '(none)', tot=n, Acc=round(a * 100, 2), Score=round(s * 100, 2),
        ))
    rows2.append(dict(Category='Overall', tot=overall['N'],
                      Acc=round(overall['Overall_Acc'] * 100, 2),
                      Score=round(overall['Overall_Score'] * 100, 2)))
    score_fine = pd.DataFrame(rows2)
    dump(score_fine, get_intermediate_file_path(eval_file, '_prog_score_fine' + tag, 'csv'))
    return score


class ProgMMVet(MMVet):
    """MMVet + MMVet_Hard, programmatic scoring (no judge)."""
    DEFAULT_JUDGE_MODEL = 'exact_matching'
    DATASET_URL = {'MMVet_Prog': '', 'MMVet_Hard_Prog': ''}
    DATASET_MD5 = {}

    @classmethod
    def evaluate(cls, eval_file, **judge_kwargs):
        return _prog_evaluate(eval_file)


class ProgMMVetV2(MMVetV2):
    """MM-Vet v2 (517 items, 7 capabilities incl. seq), programmatic scoring."""
    DEFAULT_JUDGE_MODEL = 'exact_matching'
    DATASET_URL = {'MMVetV2_Prog': ''}
    DATASET_MD5 = {}

    @classmethod
    def evaluate(cls, eval_file, **judge_kwargs):
        return _prog_evaluate(eval_file)
