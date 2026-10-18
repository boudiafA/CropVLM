"""Recorded crop-alias masking with color-orange context handling."""
import re

CULTIVARS = {
    'apple':
    ['red delicious', 'golden delicious', 'granny smith', 'honeycrisp', 'mcintosh', 'gala', 'fuji'],
    'mango': [
        'alphonso', 'haden', 'keitt', 'tommy atkins', 'ataulfo', 'kent', 'palmer', 'carabao',
        'totapuri'
    ],
    'pear': ['bartlett', 'red anjou', 'anjou', 'bosc', 'comice', 'conference', 'williams'],
    'watermelon': ['sugar baby', 'crimson sweet', 'charleston gray', 'citrullus lanatus'],
    'kiwi': ['hayward', 'kiwi fruit'],
    'orange': ['valencia', 'hamlin', 'navel'],
    'avocado': ['hass', 'fuerte'],
    'banana': ['cavendish'],
    'olive': ['kalamata', 'manzanilla'],
    'cherry': ['bing', 'lapins', 'rainier'],
    'pumpkin': ['butternut', 'squash', 'squashes', 'gourd', 'gourds'],
    'chilli':
    ['chilis', 'pepper', 'peppers', 'cayenne', 'serrano', 'jalapeno', 'jalapeño', 'habanero'],
    'bell_pepper': ['pepper', 'peppers'],
}

COLORS = r'(?:red|yellow|green|brown|pink|blue|purple|white|black|gold|reddish|yellowish|brownish)'


def color_orange(text, start, end, crop, aliases):
    left, right = text[max(0, start - 60):start].lower(), text[end:end + 60].lower()
    if re.search(COLORS + r'[-/]$', left) or re.match(r'[-/]' + COLORS + r'\b', right): return True
    if re.match(r'\s+(?:colou?r|hues?|shades?|tints?|petals?|flesh|skin)\b', right): return True
    if re.match(r'\s+(?:and|to)\s+' + COLORS + r'\b', right): return True
    if re.search(r'\b(?:turning|turned|uniformly|predominantly)\s+$', left): return True
    # Explicit adjective before another supplied crop noun, e.g. orange pumpkins.
    other = [a for key, words in aliases.items() if key != 'orange' for a in words if a != 'citrus']
    return bool(
        re.match(
            r'\s+(?:' + '|'.join(re.escape(a)
                                 for a in sorted(other, key=len, reverse=True)) + r')\b', right))


def masker(aliases):
    words = sorted({a for values in aliases.values() for a in values}, key=lambda s: (-len(s), s))
    return re.compile(r'(?<!\w)(?:' + '|'.join(re.escape(a) for a in words) + r')(?!\w)', re.I)


def mask_caption(text, crop, aliases, pattern):
    edits, kept = [], []
    for match in pattern.finditer(text):
        if match.group().lower() == 'orange' and color_orange(text, match.start(), match.end(),
                                                              crop, aliases):
            kept.append(
                dict(start=match.start(),
                     end=match.end(),
                     word=match.group(),
                     reason='explicit_color_context'))
        else:
            edits.append((match.start(), match.end(), match.group(), 'listed_crop_alias'))
    for cultivar in sorted(CULTIVARS.get(crop, []), key=len, reverse=True):
        for match in re.finditer(r'(?<!\w)' + re.escape(cultivar) + r'(?!\w)', text, re.I):
            if not any(match.start() < b and match.end() > a for a, b, _, _ in edits):
                edits.append((match.start(), match.end(), match.group(),
                              'training_observed_cultivar_or_alias'))
    # Whole Latin species expressions are removed when the text itself states
    # a genus from the predefined aliases followed by a known epithet.
    for match in re.finditer(
            r'\b(?:Capsicum annuum|Solanum lycopersicum|Solanum melongena|Solanum tuberosum|'
            r'Citrullus lanatus|Malus domestica|Brassica oleracea|Brassica napus|Citrus sinensis|Citrus limon|'
            r'Mangifera indica|Zea mays|Cucumis sativus|Theobroma cacao|Oryza sativa|Glycine max)\b',
            text, re.I):
        edits = [e for e in edits if not (e[0] < match.end() and e[1] > match.start())]
        edits.append((match.start(), match.end(), match.group(), 'listed_binomial'))
    result = text
    for a, b, _, _ in sorted(edits, reverse=True):
        result = result[:a] + '[crop]' + result[b:]
    return result, sorted(edits), kept
