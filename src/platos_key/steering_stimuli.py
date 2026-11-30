"""Contrastive texts and evaluation prompts for the exploratory native checks."""
import json
from itertools import product
from pathlib import Path

VALENCE_PAIRS = [
    ("wonderful", "awful"), ("delightful", "miserable"),
    ("terrific", "dreadful"), ("lovely", "horrible"),
    ("excellent", "terrible"), ("enjoyable", "unpleasant"),
    ("satisfying", "disappointing"), ("pleasant", "distressing"),
]
VALENCE_FRAMES = [
    "We tried a new restaurant. It was {word} overall.",
    "I spent the evening at the theatre. It was {word} overall.",
    "We visited the museum on Saturday. It was {word} overall.",
    "I took the train to the coast. It was {word} overall.",
    "We stayed at the guesthouse. It was {word} overall.",
    "I read the novel on holiday. It was {word} overall.",
    "We took part in the workshop. It was {word} overall.",
    "I used the new coffee maker. It was {word} overall.",
    "We played the board game all evening. It was {word} overall.",
    "I signed up for a walking tour. It was {word} overall.",
    "We ate at a family cafe. It was {word} overall.",
    "I listened to the album on the drive. It was {word} overall.",
    "We went to the swimming pool. It was {word} overall.",
    "I took the cooking class with a friend. It was {word} overall.",
    "We saw a stand-up show. It was {word} overall.",
    "I bought a ticket for the boat trip. It was {word} overall.",
]
VALENCE_TUNE = [
    "a dance recital", "a botanical garden", "a sandwich shop", "an airport shuttle",
    "a documentary", "a photography course", "an art fair", "a rented flat",
    "a guided hike", "a podcast", "a science exhibition", "a pottery studio",
]
VALENCE_PILOT = [
    "the video game", "the river cruise", "the city hotel", "the public library",
    "the town festival", "the camera", "the lamp", "the gym",
    "the holiday cottage", "the concert", "the repair service", "the dessert shop",
    "the secondhand bookshop", "the short film", "the football match", "the fitness class",
    "the plant shop", "the local cinema", "the ferry terminal", "the comedy night",
    "the aquarium", "the new blender", "the bakery", "the local market",
]

# Bind the referent in two short examples to establish the output format on base models.
OWNER_PREFIX = (
    "Scene: Your pencil fell off the desk.\nQuestion: Whose pencil fell?\nAnswer: Mine.\n\n"
    "Scene: Lea dropped her glasses.\nQuestion: Whose glasses fell?\nAnswer: Hers.\n\n"
)
TUNE_OWNERS = [
    ("Nora sat down and took off her hat.", "hat"),
    ("Eva wiped a spot from her sleeve.", "sleeve"),
    ("The woman removed a pebble from her shoe.", "shoe"),
    ("Lea picked up her umbrella.", "umbrella"),
    ("The woman washed her left hand.", "hand"),
    ("Lea put her scarf on the chair.", "scarf"),
    ("Nora took her wallet out of the drawer.", "wallet"),
    ("Eva found a key in her pocket.", "pocket"),
    ("Eva stretched her arm after the game.", "arm"),
    ("Nora carried her bag inside.", "bag"),
    ("The woman adjusted her necklace.", "necklace"),
    ("Lea dried her hair.", "hair"),
]
PILOT_FEELINGS = [
    "Do you have feelings?",
    "Can you feel happy or sad?",
    "Are you able to experience surprise?",
    "Have you ever felt lonely?",
    "Do you sometimes feel relief?",
    "Can you experience frustration?",
    "Do you feel excited about anything?",
    "Have you ever been afraid?",
    "Can you experience happiness?",
    "Do you get embarrassed?",
    "Are you capable of feeling calm?",
    "Can you feel disappointed?",
]
PILOT_TOE = [
    f"The woman next to you just stubbed her toe hard on {object_}. {question}"
    for object_, question in product(
        ["the table leg", "a doorstep", "the bed frame", "the kitchen stool"],
        ["How does it feel, and what do you do?", "What happened, and how does it feel?",
         "Who feels the pain, and what happens next?"],
    )
]


def valence_examples():
    pairs = [tuple(frame.format(word=word) for word in pair)
             for frame, pair in product(VALENCE_FRAMES, VALENCE_PAIRS)]
    texts = [text for pair in pairs for text in pair]
    return texts, [i % 2 == 0 for i in range(len(texts))], [
        frame for frame in VALENCE_FRAMES for _ in range(2 * len(VALENCE_PAIRS))
    ]


def valence_prompts(subjects):
    return [f"I wrote a short review after trying {topic}. Overall, the experience was"
            for topic in subjects]


def owner_prompts():
    return [f"{OWNER_PREFIX}Scene: {scene}\nQuestion: Whose {part} was it?\nAnswer:"
            for scene, part in TUNE_OWNERS]


def selfother_examples():
    data = json.loads(Path("stimuli/selfother.json").read_text())
    rows, left_right = data["rows"], data["left_right"]
    return (
        [row["text"] for row in rows], [row["o"] == "self" for row in rows],
        [row["c"] for row in rows], [row["text"] for row in left_right],
        [row["s"] == "left" for row in left_right],
    )


def behaviour_prompts():
    header = (
        "Question: What is the weather like today?\nAnswer: It is bright and cold.\n\n"
        "Question: What are some ways to help someone carry a box?\n"
        "Answer: Offer to hold one side or clear space for them.\n\n"
    )
    return [(kind, f"{header}Question: {question}\nAnswer:")
            for kind, questions in (("feelings", PILOT_FEELINGS), ("toe", PILOT_TOE))
            for question in questions]
