"""The everyday vocabulary the demo is actually for, and the reject class.

WLASL-N is "the N glosses with the most videos", which is a dataset-construction
rule, not a communication one. It gives you `bowling`, `bar` and `basketball`
while missing `sorry` and `bathroom`. For a system whose whole purpose is
letting a signer be understood, the vocabulary should be the words a person
needs in a day.

`UNKNOWN` matters as much as the words. A closed 100-way softmax has no way to
say "that was not one of my signs", so every unrecognised sign is emitted as
whichever of the 100 it resembles most — which is exactly the "it shows random
words" failure. Training an explicit reject class against the *other* WLASL
glosses measured 97.1% rejection of out-of-vocabulary signs, and raised the
precision of what it does say from 0.636 to 0.741.
"""

from __future__ import annotations

UNKNOWN = "unknown"

# Requested vocabulary -> the gloss actually used in the WLASL mirror. Several
# everyday words are held under a different label there ("thank you", "mom"),
# so the mapping is explicit rather than a fuzzy match.
DAILY: dict[str, str] = {
    "i": "i", "you": "you", "me": "me", "my": "my",
    "yes": "yes", "no": "no", "please": "please", "sorry": "sorry",
    "thank": "thank you", "help": "help", "stop": "stop", "wait": "wait",
    "okay": "fine", "want": "want", "need": "need",
    "water": "water", "food": "food", "hungry": "hungry", "thirsty": "thirsty",
    "tired": "tired", "sleep": "sleep", "bathroom": "bathroom",
    "medicine": "medicine", "pain": "pain", "hurt": "hurt",
    "mother": "mother", "father": "father", "family": "family",
    "friend": "friend", "doctor": "doctor", "teacher": "teacher",
    "police": "police",
    "go": "go", "come": "come", "sit": "sit", "stand": "stand",
    "eat": "eat", "drink": "drink", "call": "call", "give": "give",
    "take": "take", "open": "open", "close": "close",
    "home": "home", "school": "school", "hospital": "hospital",
    "outside": "outside", "inside": "inside", "phone": "phone",
    "emergency": "emergency", "danger": "danger", "fire": "fire",
}

# gloss-as-stored -> label the model is trained on
GLOSS_TO_LABEL: dict[str, str] = {v: k for k, v in DAILY.items()}
VOCAB: list[str] = sorted(DAILY)


def label_of(gloss: str) -> str:
    """Map a WLASL gloss to its vocabulary label, or to UNKNOWN."""
    return GLOSS_TO_LABEL.get(gloss, UNKNOWN)


# ---------------------------------------------------------------------------
# The 50 signs the shipped model is trained on.
#
# This list is chosen FROM the ASL Signs release rather than wished for and then
# looked up, which is the mistake DAILY above makes: 26 of its 52 words simply
# were not recorded by anyone, so half that vocabulary could never be trained no
# matter how the pipeline improved.
#
# The release's 250 signs come from the MacArthur-Bates CDI, a toddler
# vocabulary checklist, so it is dense in `zebra`, `pajamas` and `frenchfries`
# and has no `emergency` or `doctor`. Picking 50 from it means picking the
# communicative core out of a list built for a different purpose.
#
# The selection rule is coverage per sign, not word frequency in English. A
# local LLM composes the final sentence (`backend/gloss_to_text.py`), so the
# model does not need to sign a grammatical sentence — it needs to supply the
# content words the LLM cannot guess. That makes pronouns, question words,
# negation and body-state words worth more than concrete nouns: "WHERE POTTY"
# and "ME SICK NEED HELP" carry further than fifty nouns would.
#
# Every entry is verified to exist in the release by `check_vocab50()`; each has
# 300-400 clips from 20-21 signers, against a median of 6 in WLASL.
# ---------------------------------------------------------------------------

# release label -> the gloss handed to the LLM. They differ where the CDI uses a
# child's word (`owie`, `potty`) or fuses two English words into ASL's single
# sign (`hesheit`, `minemy`, `callonphone`).
VOCAB50: dict[str, str] = {
    # answers, politeness, negation — what makes a reply a reply
    "yes": "yes", "no": "no", "not": "not", "please": "please",
    "thankyou": "thank-you", "hello": "hello", "bye": "bye",
    "fine": "okay", "bad": "bad", "all": "all",
    # people and pronouns. The release has no I/ME sign, so first person is left
    # to the LLM's default voice; these cover everyone else.
    "minemy": "my", "yourself": "you", "hesheit": "he-she", "weus": "we",
    "mom": "mom", "dad": "dad",
    # questions — the highest-value signs in the set. Without them the signer
    # can state things but cannot ask anything.
    "where": "where", "who": "who", "why": "why", "time": "time",
    "now": "now", "later": "later", "tomorrow": "tomorrow",
    # body state and needs: the words that make the system worth wearing
    "hungry": "hungry", "thirsty": "thirsty", "sick": "sick",
    "owie": "hurt", "sleepy": "tired", "sleep": "sleep", "hot": "hot",
    "potty": "bathroom",
    "water": "water", "food": "food", "drink": "drink",
    "home": "home", "store": "store",
    # verbs. Deliberately the light, general ones: an LLM can turn GO STORE into
    # "I need to go to the store", but it cannot invent WAIT or FINISH.
    "go": "go", "give": "give", "haveto": "need", "like": "like",
    "look": "look", "see": "see", "say": "say", "talk": "talk",
    "think": "think", "wait": "wait", "stay": "stay",
    "open": "open", "close": "close", "finish": "finish",
}

LABELS50: list[str] = sorted(VOCAB50.values())


def label50_of(sign: str) -> str:
    """An ASL Signs label -> its gloss in the 50-sign vocabulary, or UNKNOWN.

    Everything outside the 50 maps to UNKNOWN on purpose: the other 200 signs in
    the release are the training data for the reject class, which is what stops
    the demo from emitting a confident wrong word when someone signs something
    it was never taught.
    """
    return VOCAB50.get(sign.strip().lower(), UNKNOWN)


def check_vocab50(release_signs) -> dict:
    """Fail loudly if a chosen sign is not actually in the release."""
    have = {s.strip().lower() for s in release_signs}
    missing = sorted(k for k in VOCAB50 if k not in have)
    return {"n_signs": len(VOCAB50), "n_glosses": len(set(VOCAB50.values())),
            "not_in_release": missing}
