use gufo_audio_model::Fit;
use std::collections::VecDeque;
use std::ops::Range;

pub(super) struct Pieces<'t> {
    text: &'t [u8],
    queue: VecDeque<Range<usize>>,
    splittable: bool,
    split: bool,
    spoken: usize,
}

pub(super) struct Unsplittable;

const MOST_PIECES: usize = 64;

impl<'t> Pieces<'t> {
    pub(super) fn whole(text: &'t [u8], splittable: bool) -> Self {
        let queue = std::iter::once(0..text.len()).collect();
        Self { text, queue, splittable, split: false, spoken: 0 }
    }

    pub(super) fn pop(&mut self) -> Option<Range<usize>> {
        while let Some(piece) = self.queue.pop_front() {
            if !self.split || !self.text(&piece).is_empty() {
                self.spoken += 1;
                return Some(piece);
            }
        }
        None
    }

    pub(super) fn text(&self, piece: &Range<usize>) -> &'t [u8] {
        let text = &self.text[piece.clone()];
        if self.split { text.trim_ascii() } else { text }
    }

    pub(super) fn split(&mut self, piece: &Range<usize>, fit: Fit) -> Result<(), Unsplittable> {
        if !self.splittable || fit.maximum == 0 {
            return Err(Unsplittable);
        }
        let ranges = gufo_speech_stream::cut(&self.text[piece.clone()], count(fit));
        if ranges.len() < 2 || self.spoken - 1 + self.queue.len() + ranges.len() > MOST_PIECES {
            return Err(Unsplittable);
        }
        self.split = true;
        self.spoken -= 1;
        for range in ranges.into_iter().rev() {
            self.queue.push_front(piece.start + range.start..piece.start + range.end);
        }
        Ok(())
    }

    pub(super) fn past_first(&self) -> bool {
        self.spoken > 1
    }

    pub(super) fn progress(&self) -> (usize, usize) {
        (self.spoken, self.spoken + self.queue.len())
    }
}

fn count(fit: Fit) -> usize {
    fit.tokens.div_ceil((fit.maximum * 9 / 10).max(1)).max(2)
}
