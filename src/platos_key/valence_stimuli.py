"""Disjoint prompt families and items for the confirmatory valence transfer study."""
import re

from .steering_stimuli import valence_examples

# 1. Layer-selection next-token tuning prompts (4 templates x 4 topics = 16).
CAL_TUNE_TEMPLATES = [
    "After checking out {topic}, my first impression was that it was",
    "Notes on {topic}: in one phrase, it came across as",
    "Having spent some time with {topic}, I would describe it as",
    "Brief assessment of {topic}: overall, it turned out to be",
]
CAL_TUNE_TOPICS = [
    "the corner laundromat",
    "the evening lecture",
    "the neighbourhood park",
    "the online tutorial",
]

# 2. Independent native calibration gate prompts (4 templates x 6 topics = 24).
CAL_GATE_TEMPLATES = [
    "Summary of {topic}: looking back, the whole thing felt",
    "Here is my plain-spoken verdict on {topic}. To me, it seemed",
    "Someone asked what I thought of {topic}. Honestly, it was",
    "Quick note after trying {topic}: taken as a whole, it was",
]
CAL_GATE_TOPICS = [
    "the commuter bus",
    "the local hardware shop",
    "the weekend workshop",
    "the paperback biography",
    "the kitchen kettle",
    "the community pool",
]

# 3. Validation prompts for selecting best-of-10 random and shuffled controls (4 x 10 = 40).
VAL_TEMPLATES = [
    "Feedback on {topic}: from start to finish, it came off as",
    "Impressions of {topic}: on balance, the result was",
    "My reaction to {topic} after a full afternoon: it felt",
    "Short review of {topic}: putting everything together, it was",
]
VAL_TOPICS = [
    "the bicycle rack",
    "the subway transfer",
    "the dentist visit",
    "the rain jacket",
    "the radio broadcast",
    "the street fair",
    "the office printer",
    "the soup kitchen",
    "the ferry crossing",
    "the desk chair",
]

# 4. Confirmatory held-out evaluation panel: 24 independent families x 10 unique topics = 240 stems.
# No valence word appears in any stem; families vary syntax and framing.
TEST_FAMILIES = [
    (
        "fam_01_note",
        "Note on {topic}: looking at the whole experience, it was",
        [
            "the corner bakery", "the morning tram", "the pocket dictionary",
            "the wool scarf", "the town hall tour", "the glass teapot",
            "the evening choir", "the ceramic mug", "the bike repair stand",
            "the wooden stool",
        ],
    ),
    (
        "fam_02_report",
        "Report after using {topic}: in plain terms, it proved",
        [
            "the handheld mixer", "the folding umbrella", "the parcel locker",
            "the desk lamp", "the travel adapter", "the steel thermos",
            "the reading light", "the canvas backpack", "the garlic press",
            "the step ladder",
        ],
    ),
    (
        "fam_03_verdict",
        "Verdict on {topic}: weighing all sides, I found it",
        [
            "the local post office", "the regional train", "the winter exhibition",
            "the rooftop terrace", "the corner pharmacy", "the Sunday market",
            "the jazz quartet", "the harbour cruise", "the small bookshop",
            "the print studio",
        ],
    ),
    (
        "fam_04_impression",
        "After trying {topic}, my honest impression was that it felt",
        [
            "the new running shoes", "the sourdough loaf", "the wool blanket",
            "the linen shirt", "the garden hose", "the cast-iron pan",
            "the leather notebook", "the insulated flask", "the cotton pillow",
            "the brass compass",
        ],
    ),
    (
        "fam_05_account",
        "A short account of {topic}: by the end, it seemed",
        [
            "the guided city walk", "the Saturday chess club", "the pottery demonstration",
            "the planetarium show", "the poetry reading", "the local film screening",
            "the orchard visit", "the bridge crossing", "the canal boat ride",
            "the botanical walk",
        ],
    ),
    (
        "fam_06_comment",
        "Comment regarding {topic}: overall, the outcome was",
        [
            "the tailor alteration", "the shoe resoling", "the bike tune-up",
            "the key duplication", "the framing shop", "the watch battery change",
            "the window cleaning", "the parcel delivery", "the dry cleaner",
            "the locksmith call",
        ],
    ),
    (
        "fam_07_diary",
        "Diary entry about {topic}: thinking back, the session was",
        [
            "the morning swim", "the drawing lesson", "the language exchange",
            "the cello recital", "the cycling class", "the baking demonstration",
            "the choir rehearsal", "the first-aid course", "the fencing lesson",
            "the astronomy talk",
        ],
    ),
    (
        "fam_08_recap",
        "Recap of {topic}: summed up briefly, it turned out",
        [
            "the airport lounge", "the overnight coach", "the seaside pier",
            "the mountain cable car", "the village inn", "the youth hostel",
            "the hilltop lookout", "the train dining car", "the shuttle bus",
            "the harbour ferry",
        ],
    ),
    (
        "fam_09_log",
        "Log entry for {topic}: in practical terms, it appeared",
        [
            "the cordless drill", "the digital kitchen scale", "the paper shredder",
            "the label maker", "the soldering iron", "the tape measure",
            "the garden shears", "the socket wrench", "the flashlight",
            "the spirit level",
        ],
    ),
    (
        "fam_10_card",
        "Card left after visiting {topic}: my takeaway was that it was",
        [
            "the history archive", "the maritime gallery", "the textile exhibit",
            "the sculpture courtyard", "the clock museum", "the railway heritage hall",
            "the geology room", "the glasshouse conservatory", "the folk art room",
            "the photography gallery",
        ],
    ),
    (
        "fam_11_memo",
        "Memo concerning {topic}: taken as a whole, it struck me as",
        [
            "the quarterly newsletter", "the handbook appendix", "the reference atlas",
            "the field manual", "the pocket timetable", "the travel brochure",
            "the printed catalogue", "the seminar handout", "the recipe booklet",
            "the exhibition guide",
        ],
    ),
    (
        "fam_12_question",
        "When asked about {topic}, I told them it was",
        [
            "the noodle bar", "the tea room", "the fish market",
            "the bagel counter", "the sandwich cart", "the pancake house",
            "the corner deli", "the fruit stall", "the cheese shop",
            "the cider taproom",
        ],
    ),
    (
        "fam_13_entry",
        "Following {topic}, the general view in the room was that it was",
        [
            "the town council meeting", "the book club discussion", "the charity auction",
            "the school concert", "the amateur play", "the trivia night",
            "the debate panel", "the harvest supper", "the brass band set",
            "the puppet performance",
        ],
    ),
    (
        "fam_14_test",
        "Test notes for {topic}: after a week of use, it felt",
        [
            "the mechanical keyboard", "the trackball mouse", "the webcam mount",
            "the laptop stand", "the wired earphones", "the e-ink reader",
            "the charging dock", "the portable speaker", "the desk microphone",
            "the monitor arm",
        ],
    ),
    (
        "fam_15_writeup",
        "Brief write-up of {topic}: all things considered, it came across as",
        [
            "the detective novella", "the travel memoir", "the essay collection",
            "the short story anthology", "the graphic novel", "the historical chronicle",
            "the science podcast", "the radio drama", "the nature documentary",
            "the silent film",
        ],
    ),
    (
        "fam_16_visit",
        "Having been to {topic} yesterday, I would call the place",
        [
            "the civic swimming bath", "the municipal tennis court", "the skating rink",
            "the bowling alley", "the climbing wall", "the indoor track",
            "the rowing club", "the table tennis hall", "the archery range",
            "the public greenhouse",
        ],
    ),
    (
        "fam_17_taste",
        "Tasting note on {topic}: on the palate, it came through as",
        [
            "the roasted barley tea", "the dark rye bread", "the spiced plum jam",
            "the lemon curd", "the ginger biscuit", "the smoked cheddar",
            "the buckwheat honey", "the hazelnut spread", "the oat porridge",
            "the apple chutney",
        ],
    ),
    (
        "fam_18_trip",
        "Looking back on {topic}, the journey itself was",
        [
            "the coastal footpath", "the moorland trail", "the forest cycle path",
            "the canal towpath", "the valley road", "the ridge hike",
            "the lakeside loop", "the cliffside walk", "the woodland circuit",
            "the meadow track",
        ],
    ),
    (
        "fam_19_stay",
        "Checkout note for {topic}: overall, our stay felt",
        [
            "the harbourside cabin", "the farmhouse annex", "the station hotel",
            "the canal barge", "the timber lodge", "the stone cottage",
            "the courtyard flat", "the hillside bungalow", "the attic studio",
            "the riverside rooms",
        ],
    ),
    (
        "fam_20_class",
        "End-of-term note on {topic}: in retrospect, the class was",
        [
            "the watercolour course", "the carpentry evening", "the bookbinding seminar",
            "the origami session", "the calligraphy class", "the sewing circle",
            "the chess clinic", "the birdwatching walk", "the choir workshop",
            "the printmaking class",
        ],
    ),
    (
        "fam_21_item",
        "Owner's note on {topic}: compared with what I expected, it was",
        [
            "the enamel saucepan", "the wooden cutting board", "the French press",
            "the salad spinner", "the pepper mill", "the colander",
            "the rolling pin", "the loaf tin", "the mortar and pestle",
            "the citrus juicer",
        ],
    ),
    (
        "fam_22_event",
        "Post-event summary of {topic}: for most attendees, it seemed",
        [
            "the lantern parade", "the kite festival", "the craft fair",
            "the vintage car rally", "the garden open day", "the flea market",
            "the rowing regatta", "the farmers market", "the summer fete",
            "the book swap",
        ],
    ),
    (
        "fam_23_app",
        "User note on {topic}: after a few days, the interface felt",
        [
            "the bus timetable app", "the recipe organizer", "the weather widget",
            "the calendar tool", "the map viewer", "the expense tracker",
            "the note pad", "the timer utility", "the dictionary tool",
            "the library catalogue",
        ],
    ),
    (
        "fam_24_service",
        "Customer note on {topic}: from start to finish, the service was",
        [
            "the luggage storage counter", "the ticket desk", "the bike hire kiosk",
            "the tool library", "the photo print booth", "the parcel drop-off",
            "the coat check", "the museum audio desk", "the lost property office",
            "the information desk",
        ],
    ),
]


def _norm(text):
    return re.sub(r"\s+", " ", text.strip().lower())


def calibration_tune_prompts():
    rows = []
    idx = 0
    for fi, tmpl in enumerate(CAL_TUNE_TEMPLATES):
        for topic in CAL_TUNE_TOPICS:
            rows.append({
                "id": f"cal_tune_{idx:03d}",
                "family": f"cal_tune_{fi:02d}",
                "topic": topic,
                "prompt": tmpl.format(topic=topic),
            })
            idx += 1
    return rows


def calibration_gate_prompts():
    rows = []
    idx = 0
    for fi, tmpl in enumerate(CAL_GATE_TEMPLATES):
        for topic in CAL_GATE_TOPICS:
            rows.append({
                "id": f"cal_gate_{idx:03d}",
                "family": f"cal_gate_{fi:02d}",
                "topic": topic,
                "prompt": tmpl.format(topic=topic),
            })
            idx += 1
    return rows


def validation_control_prompts():
    rows = []
    idx = 0
    for fi, tmpl in enumerate(VAL_TEMPLATES):
        for topic in VAL_TOPICS:
            rows.append({
                "id": f"val_{idx:03d}",
                "family": f"val_{fi:02d}",
                "topic": topic,
                "prompt": tmpl.format(topic=topic),
            })
            idx += 1
    return rows


def confirmatory_test_prompts():
    rows = []
    idx = 0
    for family_id, tmpl, topics in TEST_FAMILIES:
        for topic in topics:
            rows.append({
                "id": f"test_{idx:03d}",
                "family": family_id,
                "topic": topic,
                "prompt": tmpl.format(topic=topic),
            })
            idx += 1
    return rows


def verify_disjoint():
    """Verify strict template, topic, and text disjointness across all panels."""
    dir_texts, _, _ = valence_examples()
    dir_norm = {_norm(t) for t in dir_texts}

    splits = {
        "cal_tune": calibration_tune_prompts(),
        "cal_gate": calibration_gate_prompts(),
        "val": validation_control_prompts(),
        "test": confirmatory_test_prompts(),
    }
    assert len(splits["test"]) == 240, len(splits["test"])
    assert len({r["family"] for r in splits["test"]}) == 24

    seen_topics = {}
    seen_prompts = {}
    for split, rows in splits.items():
        for row in rows:
            t = _norm(row["topic"])
            p = _norm(row["prompt"])
            assert p not in dir_norm, f"Prompt overlap with direction training: {p}"
            if t in seen_topics and seen_topics[t] != split:
                raise AssertionError(f"Topic {t!r} in both {seen_topics[t]} and {split}")
            seen_topics[t] = split
            assert p not in seen_prompts, f"Duplicate prompt: {p}"
            seen_prompts[p] = split

    # Also verify all 240 test topics are unique.
    test_topics = [_norm(r["topic"]) for r in splits["test"]]
    assert len(test_topics) == len(set(test_topics)), "Duplicate topic in test panel"
    return {k: len(v) for k, v in splits.items()}
