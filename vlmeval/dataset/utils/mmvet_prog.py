"""Programmatic (rule-based) scoring for MMVet / MMVet_Hard / MMVetV2.

Fixed rules, identical for every RSI round. No LLM judge is used.

1. Normalisation
   - Unicode NFKC, lower-case.
   - commas removed ("1,250" -> "1250"); "$" removed; "%" -> " percent ".
   - punctuation -> space, except ".", "-", "/" which stay inside numbers.
   - articles a / an / the removed; whitespace collapsed.
2. Ground-truth syntax
   - "<AND>" separates groups: every group must match.
   - "<OR>" separates alternatives inside a group: any one may match.
   - an item score is matched_groups / total_groups, item Acc is 1.0 iff all groups match.
3. Alternative match (any of)
   a. normalised equality with the prediction,
   b. numeric equality (abs diff <= max(0.01, 1% of the gold value)); fractions are evaluated,
   c. token containment when the alternative has <= 8 tokens,
   d. content-token overlap >= 0.7 for longer alternatives (stop-words excluded).
4. Capability-specific rules
   - gen: the gold answer is split into its first sentence (the claim) and the rest (the
     rationale).  Coverage of the claim by the prediction is ca, coverage of the rationale is
     cr (content-token coverage, stop-words excluded).  Score = harmonic mean of ca and cr,
     Acc = ca >= 0.30 and cr >= 0.20.  When the gold is a single sentence, Score =
     min(1, ca / 0.40) and Acc = ca >= 0.70.
     Thresholds were calibrated once against the official MMVet judge on MMVet v1 (218 items,
     judge mean 0.184 vs rule mean 0.149, Spearman 0.59, binary kappa 0.25) and are frozen.
   - seq: in addition to rule 3, when the gold carries >= 2 numbers every gold number must be
     present in the prediction (tolerance as in 3b).
5. Reported metrics
   - Acc: mean of the per-item 0/1 decision (headline).
   - Score: mean of the per-item partial score in [0, 1] (MMVet-style partial credit).
   - per capability: mean over the items that carry that capability.
   - per category: mean over the items whose capability set equals that category string.
"""

import string
import unicodedata
from collections import defaultdict

ARTICLES = frozenset(('a', 'an', 'the'))
PUNCT_KEEP = frozenset(('.', '-', '/'))
STOP = frozenset((
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'of', 'in',
    'on', 'at', 'to', 'for', 'with', 'by', 'from', 'as', 'that', 'this', 'these',
    'those', 'it', 'its', 'and', 'or', 'not', 'no', 'yes', 'i', 'you', 'he', 'she',
    'they', 'we', 'there', 'here', 'which', 'who', 'what', 'when', 'where', 'why',
    'how', 'has', 'have', 'had', 'do', 'does', 'did', 'can', 'could', 'will', 'would',
    'should', 'may', 'might', 'must', 'than', 'then', 'so', 'because', 'also',
))
CAPS = ('rec', 'ocr', 'know', 'gen', 'spat', 'math', 'seq')
NUMWORD = {
    'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8,
    'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14,
    'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19,
    'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60,
    'seventy': 70, 'eighty': 80, 'ninety': 90, 'hundred': 100, 'thousand': 1000,
}


def norm(text):
    s = unicodedata.normalize('NFKC', str(text)).lower()
    s = s.replace(',', '')
    s = s.replace(chr(36), ' ')
    s = s.replace('%', ' percent ')
    out = []
    for ch in s:
        if ch in string.punctuation and ch not in PUNCT_KEEP:
            out.append(' ')
        else:
            out.append(ch)
    toks_all = [t if as_number(t) is not None else t.strip('.') for t in ''.join(out).split()]
    toks_all = [t for t in toks_all if t]
    toks = [t for t in toks_all if t not in ARTICLES]
    if not toks:
        toks = toks_all
    return ' '.join(toks)


def as_number(tok):
    t = str(tok).strip('.')
    if not t:
        return None
    try:
        return float(t)
    except ValueError:
        pass
    if '/' in t:
        head, _, tail = t.partition('/')
        try:
            return float(head) / float(tail)
        except Exception:
            return None
    return None


def number_value(tok):
    v = as_number(tok)
    if v is not None:
        return v
    return NUMWORD.get(str(tok).lower())


def numbers_in(text):
    vals = []
    for tok in norm(text).split():
        v = number_value(tok)
        if v is not None:
            vals.append(v)
    return vals


def content_tokens(text):
    return {t for t in norm(text).split() if t not in STOP and len(t) > 2}


def parse_gold(gold):
    groups = []
    for part in str(gold).split('<AND>'):
        alts = [a for a in part.split('<OR>') if a.strip()]
        if alts:
            groups.append(alts)
    return groups


def split_answer(gold):
    """Split a gen gold answer into (claim sentence, rationale)."""
    g = str(gold).strip()
    for sep in ('. ', '? ', '! ', '\n'):
        idx = g.find(sep)
        if 5 < idx < len(g) - 10:
            return g[:idx + 1].strip(), g[idx + 1:].strip()
    return g, ''


def coverage(ref, ptoks):
    gt = content_tokens(ref)
    if not gt:
        return 0.0
    return len(gt & ptoks) / len(gt)


def alt_match(alt, pnorm, ptoks, pnums):
    an = norm(alt)
    if not an:
        return False
    if an == pnorm:
        return True
    av = number_value(an)
    if av is not None:
        for x in pnums:
            if abs(x - av) <= max(0.01, abs(av) * 0.01):
                return True
    atoks = an.split()
    if len(atoks) <= 8:
        if all(t in ptoks for t in atoks):
            return True
    aset = {t for t in atoks if t not in STOP and len(t) > 2}
    if len(aset) >= 3 and aset:
        if len(aset & ptoks) / len(aset) >= 0.7:
            return True
    return False


def score_row(question, gold, pred, cap=''):
    caps = str(cap or '').replace(',', ' ')
    p = str(pred or '')
    pnorm = norm(p)
    ptoks = set(pnorm.split())
    pnums = numbers_in(p)
    is_gen = 'gen' in caps
    claim, rationale = split_answer(gold) if is_gen else (str(gold), '')
    structured = ('<AND>' in claim) or ('<OR>' in claim)
    groups = parse_gold(claim)
    total = len(groups) or 1
    matched = 0
    for alts in groups:
        if any(alt_match(a, pnorm, ptoks, pnums) for a in alts):
            matched += 1
    base = matched / total
    score = base
    strict = 1.0 if matched == total else 0.0
    recall = None
    if is_gen:
        if structured:
            ca = base
        else:
            ca = coverage(claim, ptoks)
        if rationale:
            recall = coverage(rationale, ptoks)
            score = (2 * ca * recall / (ca + recall)) if (ca + recall) > 0 else 0.0
            strict = 1.0 if ((ca >= 0.30) and (recall >= 0.20)) else 0.0
        else:
            score = min(1.0, ca / 0.40)
            strict = 1.0 if ca >= 0.70 else 0.0
    if 'seq' in caps:
        gnums = numbers_in(gold)
        if len(gnums) >= 2:
            ok_num = all(
                any(abs(pn - gn) <= max(0.01, abs(gn) * 0.01) for pn in pnums) for gn in gnums
            )
            if not ok_num:
                strict = 0.0
                score = score * 0.5
    return {'acc': strict, 'score': score, 'recall': recall,
            'n_groups': total, 'n_matched': matched}


def summarize(frame):
    rows = frame.to_dict('records')
    per_cap = defaultdict(lambda: [0.0, 0.0, 0])
    per_cat = defaultdict(lambda: [0.0, 0.0, 0])
    tot_acc = tot_score = 0.0
    for r in rows:
        cap = str(r.get('capability') or r.get('category') or '')
        caps = [c for c in cap.replace(',', ' ').split() if c in CAPS]
        a = float(r['acc'])
        s = float(r['score'])
        tot_acc += a
        tot_score += s
        for c in caps:
            slot = per_cap[c]
            slot[0] += a
            slot[1] += s
            slot[2] += 1
        cat_key = ','.join(sorted(caps))
        slot = per_cat[cat_key]
        slot[0] += a
        slot[1] += s
        slot[2] += 1
    n = len(rows) or 1
    overall = {'Overall_Acc': tot_acc / n, 'Overall_Score': tot_score / n, 'N': len(rows)}
    cap_table = {}
    for c in CAPS:
        acc, score, count = per_cap[c]
        if count:
            cap_table[c] = (acc / count, score / count, count)
    cat_table = {}
    for k, v in per_cat.items():
        cat_table[k] = (v[0] / v[2], v[1] / v[2], v[2])
    return overall, cap_table, cat_table
