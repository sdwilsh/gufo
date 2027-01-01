use std::collections::VecDeque;
use std::ops::Range;

/// The pieces of a request's text still to speak, in order. One thread uses
/// it.
pub(super) struct Pieces<'t> {
    text: &'t [u8],
    queue: VecDeque<Range<usize>>,
}

impl<'t> Pieces<'t> {
    pub(super) fn whole(text: &'t [u8]) -> Self {
        Self { text, queue: std::iter::once(0..text.len()).collect() }
    }

    /// The next piece to speak.
    pub(super) fn pop(&mut self) -> Option<Range<usize>> {
        self.queue.pop_front()
    }

    /// The text the model gets for `piece`.
    pub(super) fn text(&self, piece: &Range<usize>) -> &'t [u8] {
        &self.text[piece.clone()]
    }
}
