"""Fixed GeoMo camera-motion vocabulary and option parser."""
import re
CL17 = ['Static', 'Push in', 'Pull out', 'Pan left', 'Pan right', 'Tilt up', 'Tilt down', 'Trucking left', 'Trucking right', 'Pedestal up', 'Pedestal down', 'Zoom in', 'Zoom out', 'Roll clockwise', 'Roll counterclockwise', 'Arc', 'Tracking']
PAN = ('Pan left', 'Pan right')
TILT = ('Tilt up', 'Tilt down')
ZOOM = ('Zoom in', 'Zoom out')
ROLL = ('Roll clockwise', 'Roll counterclockwise')
TRUCK = ('Trucking left', 'Trucking right')
OUT_OF_TAXONOMY = ['dolly zoom', '\\bvertigo\\b', '\\bspin', '\\bflip', 'upside down', '\\bwobbl', '\\berratic\\b']
NEGATION = ['\\bnot\\b', '\\bno (rotation|movement|camera movement|motion|zoom|pan|tilt)\\b', '\\bwithout\\b', '\\bneither\\b', '\\bnever\\b', "\\bdoesn'?t\\b", "\\bisn'?t\\b"]
STATIC_NEG_OK = ['\\bwith(out| no) (any )?(camera )?(movement|motion)\\b', '\\bno camera movement\\b', '\\bwithout moving\\b', '\\bno (movement|motion)\\b']
L, R, U, D = ('(left|leftward|leftwards)', '(right|rightward|rightwards)', '(up|upward|upwards)', '(down|downward|downwards)')
PED = ('Pedestal up', 'Pedestal down')
LEX = [('\\b(unstable|shak(e|es|ing|y)|hand-?held|jitter(y|s|ing)?|trembl(e|es|ing))\\b', ('Unstable',)), ('\\brack focus\\b|\\bfocus (shift|shifts|shifted|change|changes|changed|pull|pulls)\\b', ('Focus Shift',)), ('\\b(static|stationary|still|fixed|motionless|locked[- ]off|remains? (in )?place|stays? (in )?place|no (camera )?(movement|motion)|without moving|stayed fixed)\\b', ('Static',)), ('\\b(zoom(s|ed|ing)?|zooming) (in|into)\\b|\\bzoom[- ]in\\b', ('Zoom in',)), ('\\b(zoom(s|ed|ing)?) (out|back|away)\\b|\\bzoom[- ]out\\b', ('Zoom out',)), ('\\b(push(es|ed|ing)?|dolly|dollies|dollied|dollying|track(s|ed|ing)?) (in|forward|forwards|closer)\\b', ('Push in',)), ('\\b(pull(s|ed|ing)?|dolly|dollies|dollied|dollying|track(s|ed|ing)?) (out|back|backward|backwards|away)\\b', ('Pull out',)), ('\\bpan(s|ned|ning)? (from )?right (to|towards) (the )?left\\b', ('Pan left',)), ('\\bpan(s|ned|ning)? (from )?left (to|towards) (the )?right\\b', ('Pan right',)), (f'\\bpan(s|ned|ning)? (quickly |slowly |gradually |smoothly )?(to |towards )?(the )?{L}', ('Pan left',)), (f'\\bpan(s|ned|ning)? (quickly |slowly |gradually |smoothly )?(to |towards )?(the )?{R}', ('Pan right',)), (f'\\btilt(s|ed|ing)? (quickly |slowly |gradually |smoothly )?{U}', ('Tilt up',)), (f'\\btilt(s|ed|ing)? (quickly |slowly |gradually |smoothly )?{D}', ('Tilt down',)), (f'\\b(truck(s|ed|ing)?|trucking) (to |towards )?(the )?{L}', ('Trucking left',)), (f'\\b(truck(s|ed|ing)?|trucking) (to |towards )?(the )?{R}', ('Trucking right',)), (f'\\b(pedestal(s|ed|ing)?|boom(s|ed|ing)?|crane(s|d|ing)?|jib(s|bed|bing)?) {U}', ('Pedestal up',)), (f'\\b(pedestal(s|ed|ing)?|boom(s|ed|ing)?|crane(s|d|ing)?|jib(s|bed|bing)?) {D}', ('Pedestal down',)), ('\\bcrane(s|d)?\\b(?! (up|down|upward|downward))', PED), ('\\broll(s|ed|ing)? (counter[- ]?clockwise|anti[- ]?clockwise)\\b|\\b(counter[- ]?clockwise|anti[- ]?clockwise) (roll|rotation)\\b', ('Roll counterclockwise',)), ('\\broll(s|ed|ing)? clockwise\\b|\\bclockwise (roll|rotation)\\b', ('Roll clockwise',)), ('\\b(rotates?|rotating|rotated) (counter[- ]?clockwise|anti[- ]?clockwise)\\b', ('Roll counterclockwise',)), ('\\b(rotates?|rotating|rotated) clockwise\\b', ('Roll clockwise',)), ('\\b(camera )?roll(s|ed|ing)?\\b', ROLL), ('\\barc(s|ed|ing)?\\b|\\borbit(s|ed|ing)?\\b|\\bcircl(e|es|ed|ing) around\\b|\\b(rotates?|rotating|rotated|revolv(e|es|ing)|mov(e|es|ing)) (horizontally |slowly |smoothly )?around\\b', ('Arc',)), ('\\b(tracking|track(s|ed)?|follow(s|ed|ing)?)\\b', ('Tracking',)), ('\\bzoom(s|ed|ing)?\\b', ZOOM), ('\\bpan(s|ned|ning)?\\b', PAN), ('\\btilt(s|ed|ing)?\\b', TILT), (f'\\b(push(es|ed|ing)?|dolly|dollies|dollied)\\b(?! (out|back))', ('Push in',)), ('\\b(pull(s|ed|ing)?)\\b', ('Pull out',)), (f'\\b(move(s|d)?|moving|movement|travel(s|ling|ing)?|shift(s|ed|ing)?|slid(e|es|ing))? ?(to |towards )?(the )?(upper|top)[- ]{L}\\b', (('Pedestal up',), ('Trucking left',))), (f'\\b(move(s|d)?|moving|movement|travel(s|ling|ing)?|shift(s|ed|ing)?|slid(e|es|ing))? ?(to |towards )?(the )?(upper|top)[- ]{R}\\b', (('Pedestal up',), ('Trucking right',))), (f'\\b(move(s|d)?|moving|movement|travel(s|ling|ing)?|shift(s|ed|ing)?|slid(e|es|ing))? ?(to |towards )?(the )?(lower|bottom)[- ]{L}\\b', (('Pedestal down',), ('Trucking left',))), (f'\\b(move(s|d)?|moving|movement|travel(s|ling|ing)?|shift(s|ed|ing)?|slid(e|es|ing))? ?(to |towards )?(the )?(lower|bottom)[- ]{R}\\b', (('Pedestal down',), ('Trucking right',))), (f'\\b(move(s|d)?|moving|travel(s|ling|ing)?|shift(s|ed|ing)?|slid(e|es|ing)|go(es)?|movement) (the camera |the lens )?(quickly |slowly |gradually |smoothly |horizontally |sideways )?(to |towards )?(the )?{L}\\b|\\b{L} (camera )?(movement|motion)\\b', ('Trucking left',)), (f'\\b(move(s|d)?|moving|travel(s|ling|ing)?|shift(s|ed|ing)?|slid(e|es|ing)|go(es)?|movement) (the camera |the lens )?(quickly |slowly |gradually |smoothly |horizontally |sideways )?(to |towards )?(the )?{R}\\b|\\b{R} (camera )?(movement|motion)\\b', ('Trucking right',)), (f'\\b(move(s|d)?|moving|travel(s|ling|ing)?|rise(s)?|rising|ascend(s|ing)?|go(es)?|lift(s|ed|ing)?) (quickly |slowly |gradually |smoothly )?{U}\\b|\\b{U} (camera )?(movement|motion)\\b|\\b(rises|rising|ascends|ascending)\\b', ('Pedestal up',)), (f'\\b(move(s|d)?|moving|travel(s|ling|ing)?|lower(s|ed|ing)?|descend(s|ing)?|go(es)?|drop(s|ped|ping)?) (quickly |slowly |gradually |smoothly )?{D}\\b|\\b{D} (camera )?(movement|motion)\\b|\\b(descends|descending)\\b', ('Pedestal down',)), ('\\b(move(s|d)?|moving|travel(s|ling|ing)?|go(es)?|advanc(e|es|ing))\\b (quickly |slowly |gradually |continuously )?(forward|forwards|closer|toward(s)?|in)\\b|\\bforward (camera )?(movement|motion)\\b', ('Push in',)), ('\\b(move(s|d)?|moving|travel(s|ling|ing)?|go(es)?|retreat(s|ing)?)\\b (quickly |slowly |gradually |continuously )?(backward|backwards|back|away)\\b|\\bbackward (camera )?(movement|motion)\\b', ('Pull out',))]
LEX = [(p_, c_) for p_, c_ in LEX if not p_.startswith('\\bcrane(s|d)?\\b(?!')]

class Opt(tuple):
    """an OPTIONAL single-class component (A18 ontology): neither required nor penalised for the option that names it"""
LEX = [(p_, (list(c_) if isinstance(c_[0], tuple) else [c_], ())) for p_, c_ in LEX]
LEX = [(re.compile(p), c) for p, c in LEX]
CL19 = CL17 + ['Unstable', 'Focus Shift']
GENERIC_LEFTOVER = re.compile('\\b(rotat(e|es|ed|ing|ion|ional)|turn(s|ed|ing)?|swivel|sweep(s|ing)?)\\b')

def _norm(s):
    s = str(s).strip()
    s = s[3:] if len(s) > 3 and s[1:3] == '. ' and s[0].isalpha() else s
    s = s.lower().replace('’', "'").strip().rstrip('.!')
    s = re.sub('^(yes|no)[,.]\\s*', '', s)
    s = re.sub('\\b(fristly|fisrtly|firstly|first)\\b,?', '', s)
    return re.sub('\\s+', ' ', s).strip()

def _stage(txt):
    """one temporal stage -> list of components, or None (unparseable)"""
    t = ' ' + txt + ' '
    for p in OUT_OF_TAXONOMY:
        if re.search(p, t):
            return None
    neg_ok = any((re.search(p, t) for p in STATIC_NEG_OK))
    if not neg_ok and any((re.search(p, t) for p in NEGATION)):
        return None
    comps, spans = ([], [])
    for rx, c in LEX:
        for m in rx.finditer(t):
            a, b = m.span()
            if b - a == 0 or any((a < y and x < b for x, y in spans)):
                continue
            spans.append((a, b))
            req, opt = c
            for cc in req:
                k = next((i for i, x in enumerate(comps) if tuple(x) == tuple(cc)), None)
                if k is None:
                    comps.append(cc)
                elif isinstance(comps[k], Opt):
                    comps[k] = cc
            for cc in opt:
                if not any((tuple(x) == tuple(cc) for x in comps)):
                    comps.append(cc)
    rest = t
    for a, b in sorted(spans, reverse=True):
        rest = rest[:a] + ' ' + rest[b:]
    if GENERIC_LEFTOVER.search(rest):
        return None
    if not any((not isinstance(x, Opt) for x in comps)):
        return None
    if ('Static',) in comps and len(comps) > 1:
        return None
    return comps

def parse(option):
    s = _norm(option)
    if not s:
        return None
    parts = [p for p in re.split(',?\\s*\\b(?:and )?then\\b,?|,?\\s*\\bfinally\\b,?|,?\\s*\\bafterwards?\\b,?|,?\\s*\\bfollowed by\\b', s) if p.strip()]
    stages = []
    for p in parts:
        st = _stage(p.strip(' ,'))
        if st is None:
            return None
        stages.append(st)
    return stages or None

def classes_of(parsed):
    return sorted({c for st in parsed for comp in st for c in comp}) if parsed else []
if __name__ == '__main__':
    import sys
    for line in sys.stdin:
        o = line.rstrip('\n')
        print(repr(o), '->', parse(o))
