//! Speech segments of streamed text. Boundaries depend on the text, not on
//! how it arrives: a Latin mark waits for the whitespace after it, so a
//! decimal point does not split. Splitting is opt-in, because it changes the
//! future context the model sees.

use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Granularity {
    None,
    Sentence,
    Clause,
}

const SENTENCE_MARKS: [&str; 4] = ["。", "！", "？", "।"];
const CLAUSE_MARKS: [&str; 4] = ["，", "；", "：", "،"];
const LONGEST_MARK: usize = longest(&SENTENCE_MARKS, longest(&CLAUSE_MARKS, 1));
/// A cut moves at most this fraction of the average piece from its target.
const REACH_PER_PIECE: usize = 8;

/// Text waiting for a boundary. Each byte is scanned once: only the last two
/// bytes can still begin a boundary that more text completes (a Latin mark
/// before its whitespace, or a split multibyte mark), so a scan resumes there.
#[derive(Debug, Default)]
pub struct Segmenter {
    pending: Vec<u8>,
    scanned: usize,
}

impl Segmenter {
    pub fn push(&mut self, text: &[u8]) {
        self.pending.extend_from_slice(text);
    }

    /// Removes the complete segments; `flush` also takes the remainder.
    pub fn take(&mut self, granularity: Granularity, flush: bool) -> Vec<Vec<u8>> {
        let mut segments = Vec::new();
        if granularity != Granularity::None {
            let text = &self.pending;
            let mut start = 0;
            let mut i = self.scanned;
            while i < text.len() {
                match boundary(text, i, granularity == Granularity::Clause) {
                    Some(end) => {
                        segments.push(text[start..end].to_vec());
                        start = end;
                        i = end;
                    }
                    None => i += 1,
                }
            }
            self.pending.drain(..start);
        }
        if flush && !self.pending.is_empty() {
            segments.push(std::mem::take(&mut self.pending));
        }
        self.scanned = self.pending.len().saturating_sub(2);
        segments
    }
}

/// `text` cut into `pieces` consecutive, nonempty ranges of about equal length
/// that cover it. Each cut is the strongest boundary near its target: the end
/// of a sentence, else of a clause, else whitespace, else any character. Never
/// cuts inside a character, so a text of fewer characters has fewer ranges.
pub fn cut(text: &[u8], pieces: usize) -> Vec<Range<usize>> {
    let pieces = pieces.max(1);
    let reach = (text.len() / pieces / REACH_PER_PIECE).max(1);
    let mut ranges = Vec::with_capacity(pieces);
    let mut start = 0;
    for k in 1..pieces {
        let target = text.len() * k / pieces;
        let window = target.saturating_sub(reach).max(start + 1)..(target + reach + 1);
        let best = window
            .filter(|&at| at < text.len())
            .filter_map(|at| strength(text, at).map(|strength| (strength, at)))
            .max_by_key(|&(strength, at)| (strength, std::cmp::Reverse(at.abs_diff(target))));
        let Some(end) = best.map(|(_, at)| at).or_else(|| next_char(text, target.max(start + 1)))
        else {
            break;
        };
        ranges.push(start..end);
        start = end;
    }
    ranges.push(start..text.len());
    ranges
}

const fn longest(marks: &[&str], mut most: usize) -> usize {
    let mut i = 0;
    while i < marks.len() {
        if marks[i].len() > most {
            most = marks[i].len();
        }
        i += 1;
    }
    most
}

fn next_char(text: &[u8], from: usize) -> Option<usize> {
    (from..text.len()).find(|&at| strength(text, at).is_some())
}

/// How good a place `at` is to cut `text`, from a sentence's end (3) down to
/// any character (0); `None` inside a character.
fn strength(text: &[u8], at: usize) -> Option<u8> {
    let ends = |clause| {
        (at.saturating_sub(LONGEST_MARK)..at).any(|i| boundary(text, i, clause) == Some(at))
    };
    if text[at] & 0xc0 == 0x80 {
        None
    } else if ends(false) {
        Some(3)
    } else if ends(true) {
        Some(2)
    } else if text[at].is_ascii_whitespace() {
        Some(1)
    } else {
        Some(0)
    }
}

/// The end of a segment whose boundary starts at `i`.
fn boundary(text: &[u8], i: usize, clause: bool) -> Option<usize> {
    let c = text[i];
    if c == b'\n' {
        return Some(i + 1);
    }
    let latin = matches!(c, b'.' | b'!' | b'?') || (clause && matches!(c, b',' | b';' | b':'));
    if latin && matches!(text.get(i + 1), Some(b' ' | b'\n' | b'\t')) {
        return Some(i + 1);
    }
    let marks = if clause { &CLAUSE_MARKS[..] } else { &[] };
    SENTENCE_MARKS
        .iter()
        .chain(marks)
        .find(|mark| text[i..].starts_with(mark.as_bytes()))
        .map(|mark| i + mark.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(parts: &[&[u8]], granularity: Granularity) -> Vec<String> {
        let mut segmenter = Segmenter::default();
        let mut out = Vec::new();
        for (n, part) in parts.iter().enumerate() {
            segmenter.push(part);
            out.extend(segmenter.take(granularity, n + 1 == parts.len()));
        }
        out.into_iter().map(|s| String::from_utf8(s).unwrap()).collect()
    }

    const TEXT: &str = "Value 3.14 is fine. Next phrase! Then 中文。";

    #[test]
    fn sentences_ignore_decimal_points_and_split_points() {
        let expected = ["Value 3.14 is fine.", " Next phrase!", " Then 中文。"];
        assert_eq!(run(&[TEXT.as_bytes()], Granularity::Sentence), expected);
        let bytes = TEXT.as_bytes();
        for split in 0..=bytes.len() {
            let parts = [&bytes[..split], &bytes[split..]];
            assert_eq!(run(&parts, Granularity::Sentence), expected, "split {split}");
        }
        let singles: Vec<&[u8]> = bytes.chunks(1).collect();
        assert_eq!(run(&singles, Granularity::Sentence), expected);
    }

    #[test]
    fn granularities() {
        let text = "a, b; c: d. e\nf，g।h";
        assert_eq!(run(&[text.as_bytes()], Granularity::None), [text]);
        assert_eq!(
            run(&[text.as_bytes()], Granularity::Sentence),
            ["a, b; c: d.", " e\n", "f，g।", "h"]
        );
        assert_eq!(
            run(&[text.as_bytes()], Granularity::Clause),
            ["a,", " b;", " c:", " d.", " e\n", "f，", "g।", "h"]
        );
    }

    #[test]
    fn every_mark_splits_the_same_one_byte_at_a_time() {
        let text = "a。b！c？d।e，f；g：h،i. j";
        for (granularity, count) in [(Granularity::Sentence, 6), (Granularity::Clause, 10)] {
            let singles: Vec<&[u8]> = text.as_bytes().chunks(1).collect();
            let whole = run(&[text.as_bytes()], granularity);
            assert_eq!(run(&singles, granularity), whole);
            assert_eq!(whole.len(), count, "{whole:?}");
        }
    }

    #[test]
    fn a_trailing_mark_waits_for_more_text() {
        let mut segmenter = Segmenter::default();
        segmenter.push(b"Hi.");
        assert!(segmenter.take(Granularity::Sentence, false).is_empty());
        segmenter.push(b" there");
        assert_eq!(segmenter.take(Granularity::Sentence, false), [b"Hi.".to_vec()]);
        assert_eq!(segmenter.take(Granularity::Sentence, true), [b" there".to_vec()]);
        assert!(segmenter.take(Granularity::Sentence, true).is_empty());
    }

    fn pieces(text: &str, count: usize) -> Vec<&str> {
        cut(text.as_bytes(), count).into_iter().map(|range| &text[range]).collect()
    }

    #[test]
    fn a_cut_covers_the_text_in_order_at_character_starts() {
        let long = TEXT.repeat(40);
        let texts =
            ["", "a", TEXT, "中文。日本語、한국어！ मैं ठीक हूँ। 終わり", "🙂🙂🙂", "unbroken", &long];
        for text in texts {
            for count in 1..=12 {
                let ranges = cut(text.as_bytes(), count);
                assert!(ranges.len() <= count, "{text:?} in {count}: {ranges:?}");
                assert_eq!(ranges.first().map(|range| range.start), Some(0));
                assert_eq!(ranges.last().map(|range| range.end), Some(text.len()));
                assert!(ranges.windows(2).all(|pair| pair[0].end == pair[1].start));
                assert!(text.is_empty() || ranges.iter().all(|range| !range.is_empty()));
                assert!(ranges.iter().all(|range| text.is_char_boundary(range.start)));
                assert_eq!(pieces(text, count).concat(), text);
            }
        }
        assert_eq!(pieces("🙂🙂🙂", 5), ["🙂", "🙂", "🙂"]);
        assert_eq!(pieces(&long, 4).len(), 4);
    }

    fn words(marks: &[(usize, &str)]) -> String {
        let mut text = "word ".repeat(160).into_bytes();
        for &(at, mark) in marks {
            text[at..at + mark.len()].copy_from_slice(mark.as_bytes());
        }
        String::from_utf8(text).unwrap()
    }

    #[test]
    fn a_cut_takes_a_sentence_then_a_clause_then_whitespace_near_its_target() {
        let halves = |text: &str| pieces(text, 2).first().map(|first| first.len());
        assert_eq!(halves(&words(&[(363, "."), (383, ",")])), Some(364));
        assert_eq!(halves(&words(&[(363, "。 ")])), Some(366));
        assert_eq!(halves(&words(&[(383, ",")])), Some(384));
        assert_eq!(halves(&words(&[])), Some(399));
        assert_eq!(halves(&"x".repeat(800)), Some(400));
        assert_eq!(halves(&"中".repeat(301)), Some(450));
        assert_eq!(halves(&words(&[(303, ".")])), Some(399));
    }
}
