import random


SEED = 42


INSTITUTIONS = [

    "Aster Ridge Campus",

    "Cobalt Grove Campus",

    "Dawnfield Campus",

    "Ember Lake Campus",

    "Fernwood Campus",

    "Granite Hill Campus",

    "Hazel Creek Campus",

    "Ivory Peak Campus",

    "Juniper Bay Campus",

    "Maple Crest Campus",

    "Birch Valley Campus",

    "Lumen Park Campus"
]


# Each category defines a target event, a similar
# distractor event, a fact template and four
# question paraphrases.

CATEGORIES = [

    {
        "name": "award",

        "events": (
            "Innovation Challenge",
            "Robotics Challenge"
        ),

        "statement": (
            "The first prize for the "
            "{institution} {event} is {value}."
        ),

        "questions": [

            "What is the first prize for the "
            "{institution} {event}?",

            "How much does the winner of the "
            "{institution} {event} receive?",

            "What award is given to the first-place "
            "participant in the {institution} {event}?",

            "What is the prize amount for winning the "
            "{institution} {event}?"
        ]
    },

    {
        "name": "weekday",

        "events": (
            "Research Circle",
            "Programming Circle"
        ),

        "statement": (
            "The {institution} {event} "
            "meets every {value}."
        ),

        "questions": [

            "On which day does the "
            "{institution} {event} meet?",

            "When is the weekly meeting of the "
            "{institution} {event}?",

            "Which weekday is assigned to the "
            "{institution} {event}?",

            "What day should students attend the "
            "{institution} {event}?"
        ]
    },

    {
        "name": "venue",

        "events": (
            "Data Science Workshop",
            "Cybersecurity Workshop"
        ),

        "statement": (
            "The {institution} {event} "
            "is held in {value}."
        ),

        "questions": [

            "Where is the {institution} "
            "{event} held?",

            "What is the venue of the "
            "{institution} {event}?",

            "Where should participants attend the "
            "{institution} {event}?",

            "Which location hosts the "
            "{institution} {event}?"
        ]
    },

    {
        "name": "registration_portal",

        "events": (
            "AI Research Symposium",
            "Computing Research Symposium"
        ),

        "statement": (
            "Registrations for the "
            "{institution} {event} are handled "
            "through the {value}."
        ),

        "questions": [

            "Which portal handles registration for "
            "the {institution} {event}?",

            "Where should I register online for the "
            "{institution} {event}?",

            "Which online system is used to sign up "
            "for the {institution} {event}?",

            "What is the registration platform for "
            "the {institution} {event}?"
        ]
    },

    {
        "name": "certificate_collection",

        "events": (
            "Digital Skills Programme",
            "Technical Skills Programme"
        ),

        "statement": (
            "Certificates for the {institution} "
            "{event} can be collected from {value}."
        ),

        "questions": [

            "Where can I collect certificates for "
            "the {institution} {event}?",

            "Which room distributes certificates "
            "for the {institution} {event}?",

            "Where should participants go to pick "
            "up certificates for the "
            "{institution} {event}?",

            "What is the certificate collection "
            "location for the {institution} {event}?"
        ]
    },

    {
        "name": "duration",

        "events": (
            "Engineering Design Presentation",
            "Software Design Presentation"
        ),

        "statement": (
            "The maximum duration of the "
            "{institution} {event} is {value}."
        ),

        "questions": [

            "What is the maximum duration of the "
            "{institution} {event}?",

            "How much time is available for the "
            "{institution} {event}?",

            "What is the time limit for the "
            "{institution} {event}?",

            "How long may the {institution} "
            "{event} last?"
        ]
    },

    {
        "name": "deadline",

        "events": (
            "Research Skills Programme",
            "Technical Writing Programme"
        ),

        "statement": (
            "The registration deadline for the "
            "{institution} {event} is {value}."
        ),

        "questions": [

            "What is the registration deadline "
            "for the {institution} {event}?",

            "When does registration close for "
            "the {institution} {event}?",

            "By which date must I register for "
            "the {institution} {event}?",

            "What is the last registration date "
            "for the {institution} {event}?"
        ]
    },

    {
        "name": "start_time",

        "events": (
            "Embedded Systems Workshop",
            "Sensors Workshop"
        ),

        "statement": (
            "The {institution} {event} "
            "begins at {value}."
        ),

        "questions": [

            "What time does the {institution} "
            "{event} start?",

            "At what time does the {institution} "
            "{event} begin?",

            "When should participants arrive for "
            "the start of the {institution} {event}?",

            "What is the starting time of the "
            "{institution} {event}?"
        ]
    },

    {
        "name": "capacity",

        "events": (
            "Machine Learning Clinic",
            "Robotics Design Clinic"
        ),

        "statement": (
            "The participant capacity of the "
            "{institution} {event} is {value}."
        ),

        "questions": [

            "What is the participant capacity "
            "of the {institution} {event}?",

            "How many participants can attend "
            "the {institution} {event}?",

            "What is the maximum number of "
            "participants in the "
            "{institution} {event}?",

            "How many seats are available in "
            "the {institution} {event}?"
        ]
    },

    {
        "name": "contact",

        "events": (
            "Student Research Forum",
            "Student Design Forum"
        ),

        "statement": (
            "The designated contact for the "
            "{institution} {event} is the {value}."
        ),

        "questions": [

            "Who is the designated contact for "
            "the {institution} {event}?",

            "Who should students contact regarding "
            "the {institution} {event}?",

            "Who handles queries about the "
            "{institution} {event}?",

            "Which person is responsible for "
            "enquiries about the "
            "{institution} {event}?"
        ]
    }
]


def value_pool(category):
    """Return possible facts for a category."""

    if category == "award":

        return [
            f"Rs {amount}"
            for amount in range(6000, 16000, 500)
        ]

    if category == "weekday":

        return [

            "Monday",

            "Tuesday",

            "Wednesday",

            "Thursday",

            "Friday",

            "Saturday",

            "Sunday"
        ]

    if category == "venue":

        return [

            f"Seminar Hall {number}"

            for number in range(1, 21)
        ]

    if category == "registration_portal":

        return [

            f"{name} portal"

            for name in [

                "Aurora",

                "Pioneer",

                "Horizon",

                "Nexus",

                "Equinox",

                "Meridian",

                "Orbit",

                "Vertex",

                "Zenith",

                "Summit",

                "Compass",

                "Catalyst"
            ]
        ]

    if category == "certificate_collection":

        return [

            f"Room {number}"

            for number in range(301, 341)
        ]

    if category == "duration":

        return [

            f"{number} minutes"

            for number in range(15, 46, 3)
        ]

    if category == "deadline":

        return [

            f"{day} {month}"

            for month in [

                "January",

                "March",

                "May",

                "September",

                "November"
            ]

            for day in [5, 9, 13, 17, 21, 25]
        ]

    if category == "start_time":

        return [

            f"{hour}:{minute:02d} {period}"

            for period in ["AM", "PM"]

            for hour in range(1, 12)

            for minute in [0, 15, 30, 45]

            if (
                period == "AM" and hour >= 8
            ) or (
                period == "PM" and hour <= 6
            )
        ]

    if category == "capacity":

        return [

            f"{number} participants"

            for number in range(20, 101, 5)
        ]

    if category == "contact":

        return [

            "Technical Mentor",

            "Programme Director",

            "Faculty Coordinator",

            "Research Supervisor",

            "Student Coordinator",

            "Academic Convenor",

            "Workshop Leader",

            "Department Secretary"
        ]

    raise ValueError(
        f"Unknown category: {category}"
    )


def build_documents(texts, correct_text=None):
    """Assign local document IDs to supplied evidence."""

    documents = []

    gold_id = None

    for index, text in enumerate(
        texts,
        start=1
    ):

        document_id = f"D{index:02d}"

        documents.append({

            "document_id": document_id,

            "text": text
        })

        if text == correct_text:

            gold_id = document_id

    return documents, gold_id


def build_group(
    institution,
    institution_index,
    category,
    category_index,
    rng
):
    """Build four positive and one negative example."""

    category_name = category["name"]

    target_event, distractor_event = (
        category["events"]
    )

    target_value, distractor_value = rng.sample(

        value_pool(category_name),

        2
    )

    template = category["statement"]

    correct_text = template.format(

        institution=institution,

        event=target_event,

        value=target_value
    )

    distractor_text = template.format(

        institution=institution,

        event=distractor_event,

        value=distractor_value
    )

    unrelated_text = (

        f"Participants attending the {institution} "

        f"{target_event} must bring their student ID."
    )

    group_id = (

        f"G{institution_index:02d}-"

        f"{category_index:02d}"
    )

    examples = []

    questions = [

        question.format(

            institution=institution,

            event=target_event
        )

        for question in category["questions"]
    ]

    # Four positive examples.
    # Alternate the correct document's rank.

    for index, question in enumerate(
        questions,
        start=1
    ):

        texts = [

            correct_text,

            distractor_text
        ]

        if index % 2 == 0:

            texts.reverse()

        documents, gold_id = build_documents(

            texts,

            correct_text
        )

        examples.append({

            "id": f"{group_id}-{index}",

            "group_id": group_id,

            "institution": institution,

            "category": category_name,

            "question": question,

            "documents": documents,

            "answerable": True,

            "correct_document_id": gold_id,

            "expected_keyword": target_value,

            "reference_answer": target_value
        })

    # Counterfactual negative example:
    #
    # Keep the question unchanged, remove the correct
    # fact, and retain two plausible distractors.

    negative_texts = [

        distractor_text,

        unrelated_text
    ]

    rng.shuffle(negative_texts)

    documents, _ = build_documents(
        negative_texts
    )

    examples.append({

        "id": f"{group_id}-5",

        "group_id": group_id,

        "institution": institution,

        "category": category_name,

        "question": questions[0],

        "documents": documents,

        "answerable": False,

        "correct_document_id": None,

        "expected_keyword": None,

        "reference_answer": "I don't know."
    })

    return examples


def generate_dataset(seed=SEED):
    """Generate 600 examples with institution-level splits."""

    rng = random.Random(seed)

    splits = {

        "train": [],

        "validation": [],

        "test": []
    }

    for institution_index, institution in enumerate(

        INSTITUTIONS,

        start=1
    ):

        if institution_index <= 10:

            split = "train"

        elif institution_index == 11:

            split = "validation"

        else:

            split = "test"

        for category_index, category in enumerate(

            CATEGORIES,

            start=1
        ):

            examples = build_group(

                institution,

                institution_index,

                category,

                category_index,

                rng
            )

            splits[split].extend(examples)

    # Shuffle examples without mixing institutions
    # between training and evaluation splits.

    for examples in splits.values():

        rng.shuffle(examples)

    return splits