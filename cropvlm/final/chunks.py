"""Lossless sentence and word-boundary native-context chunks."""
import re


def chunk_captions(captions, tokenizer):
    # Preserve words and order; split at sentences, then bisect only overlong spans.
    segments = [[s.strip() for s in re.split(r'(?<=[.!?;:])\s+|\n+', text) if s.strip()]
                for text in captions]
    assert all(segments)
    for iteration in range(32):
        flat = [s for parts in segments for s in parts]
        lengths = []
        for start in range(0, len(flat), 512):
            lengths.extend(tokenizer.token_lengths(flat[start:start + 512]))
        if max(lengths) <= tokenizer.context_length:
            assert all(' '.join(parts).split() == caption.split()
                       for parts, caption in zip(segments, captions))
            return segments
        offset = 0
        updated = []
        for parts in segments:
            new = []
            for text in parts:
                length = lengths[offset]
                offset += 1
                if length <= tokenizer.context_length:
                    new.append(text)
                    continue
                words = text.split()
                assert len(words) > 1, (
                    'Single word exceeds native context; requires explicit review', text, length)
                mid = len(words) // 2
                new.extend((' '.join(words[:mid]), ' '.join(words[mid:])))
            updated.append(new)
        segments = updated
    raise RuntimeError('Caption chunking did not converge')
