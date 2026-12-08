"""Prompts for the LLM judge, one per label it produces.

``edu`` is the FineWeb-Edu additive 0-5 educational-value scale. It rates encyclopedic
text far above everyday text: on a sample of our web data, sports news made up 13% of
the 0-point documents but 1% of the top ones, so filtering on it alone would remove whole
topics. The other rubrics split "quality" into separate, topic-neutral axes:

- ``lang``: quality of the Vietnamese writing itself, whatever the subject;
- ``info``: how much concrete information or knowledge the text carries, on any topic;
- ``topic``: a coarse subject label, so selection can keep the best text of every topic.

Every prompt ends by asking for a single choice token (a digit or a letter), which the
judge reads from one forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass

_HEAD = "Below is an extract from a Vietnamese document.\n\n"
_TAIL = "\n\nThe extract:\n<extract>\n{text}\n</extract>\n\n"
_DIGIT = "Reply with a single digit from 0 to 5 and nothing else."

EDU = (
    "Below is an extract from a Vietnamese web page. Evaluate whether it has high educational "
    "value and could be useful in an educational setting, using this additive 5-point scoring "
    "system. Points accumulate for each satisfied criterion:\n\n"
    "- Add 1 point if the extract provides some basic information relevant to educational "
    "topics, even if it includes some irrelevant or non-academic content like advertisements.\n"
    "- Add another point if it addresses certain elements pertinent to education but does not "
    "align closely with educational standards; it may mix educational content with "
    "non-educational material or present information in a disorganized way.\n"
    "- Award a third point if it is appropriate for educational use and introduces key concepts "
    "relevant to school curricula; it is coherent, though it may not be comprehensive.\n"
    "- Grant a fourth point if it is highly relevant and beneficial for educational purposes, "
    "with a clear and consistent writing style, similar to a chapter from a textbook or a "
    "tutorial.\n"
    "- Bestow a fifth point if it is outstanding in its educational value, perfectly suited for "
    "teaching, with detailed reasoning and no non-educational content.\n\n"
    "Score 0 if none of the criteria apply (spam, ads, navigation text, very short or broken "
    "text)." + _TAIL + _DIGIT
)

LANG = (
    _HEAD + "Rate only the quality of its Vietnamese writing, NOT its topic and NOT its "
    "educational value: a well-written sports report, story, recipe, forum discussion or "
    "dialogue can score 5. Use this additive 5-point scale:\n\n"
    "- Add 1 point if it is mostly readable Vietnamese prose or dialogue, not a list of "
    "keywords, menus, navigation, code or tables.\n"
    "- Add 1 point if the sentences are grammatical and correctly spelled with proper "
    "diacritics, with few typos.\n"
    "- Add 1 point if it is coherent: ideas connect and the text stays on its subject.\n"
    "- Add 1 point if the phrasing is natural and idiomatic Vietnamese, not machine-translated "
    "and not keyword-stuffed SEO text.\n"
    "- Add 1 point if it is fluent and engaging, clearly the work of a skilled writer or "
    "speaker, with varied sentences.\n\n"
    "Score 0 for spam, boilerplate, gibberish, or text that is mostly not Vietnamese."
    + _TAIL
    + _DIGIT
)

INFO = (
    _HEAD + "Rate how much useful information or knowledge it contains, on ANY topic "
    "(science, history, news, sports, cooking, health, law, technology, everyday life). "
    "Use this additive 5-point scale:\n\n"
    "- Add 1 point if it contains at least some concrete facts or information.\n"
    "- Add 1 point if a reader learns something specific (facts, events, explanations or "
    "practical steps) with little filler or advertising.\n"
    "- Add 1 point if the information is substantial and organised, giving causes, context or "
    "how something works.\n"
    "- Add 1 point if it is detailed and careful, like a good article, report or guide on "
    "its subject.\n"
    "- Add 1 point if it is exceptionally informative, with in-depth explanation or reasoning "
    "that an expert would value.\n\n"
    "Score 0 for ads, spam, navigation text or text without information." + _TAIL + _DIGIT
)

TOPICS = {
    "A": "science and technology",
    "B": "health and medicine",
    "C": "education and study",
    "D": "economy, finance and business",
    "E": "politics, law and society",
    "F": "sports",
    "G": "entertainment, culture and arts",
    "H": "everyday life, travel and food",
    "I": "history and geography",
    "J": "advertising, shopping or other",
}
TOPIC = (
    _HEAD
    + "Which ONE category best describes its main subject?\n\n"
    + "\n".join(f"{k}. {v}" for k, v in TOPICS.items())
    + _TAIL
    + "Reply with a single letter from A to J and nothing else."
)


@dataclass(frozen=True)
class Rubric:
    prompt: str
    choices: tuple[str, ...]  # single-token answers
    numeric: bool  # True: report the expected value; False: the most likely choice


RUBRICS: dict[str, Rubric] = {
    "edu": Rubric(EDU, tuple("012345"), numeric=True),
    "lang": Rubric(LANG, tuple("012345"), numeric=True),
    "info": Rubric(INFO, tuple("012345"), numeric=True),
    "topic": Rubric(TOPIC, tuple(TOPICS), numeric=False),
}
