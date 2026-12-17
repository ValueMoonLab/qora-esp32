// Text splitting, ported from tiny_voca.infer: sentences() and finished(), plus clause splitting.
// CJK marks (。！？ for sentences, ，、；： for clauses) split without a following space.
#pragma once
// Splits `text` (modified in place) into sentences; returns the count, pointers in `out`.
// `size` is the buffer capacity: CJK splits insert a separator NUL (there is no space to
// overwrite) by shifting the tail right one byte, so the buffer needs room to grow.
int tv_split_sentences(char *text, int size, char **out, int max);
// Splits one sentence (in place) at whitespace after , ; : or an em dash.
int tv_split_clauses(char *text, int size, char **out, int max);
// Hard fallback for the memory gate: cuts at a codepoint boundary near the middle, preferring
// just after a clause mark inside the inner 50%. Returns 2 pointers in `out`, or 0 when the text
// is a single codepoint or the buffer has no room for the inserted NUL.
int tv_split_hard(char *text, int size, char **out);
// Appends "." when the text ends without a mark (buffer must have room for one byte).
void tv_finish_text(char *text);
