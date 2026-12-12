from jackal_kg_agent.command_parser import CommandParser


def test_parser_accepts_find_object_command():
    parsed = CommandParser().parse("Find my red backpack.")

    assert parsed.supported is True
    assert parsed.intent is not None
    assert parsed.intent.intent == "find_object"
    assert parsed.intent.target_text == "red backpack"
    assert parsed.intent.constraints["color"] == "red"
    assert parsed.intent.constraints["category"] == "backpack"


def test_parser_rejects_unsupported_command():
    parsed = CommandParser().parse("Drive into the hallway.")

    assert parsed.supported is False
    assert parsed.intent is None
    assert "find-object" in parsed.reason


def test_parser_extracts_multi_object_categories():
    parser = CommandParser()

    expected = {
        "Find the blue suitcase.": ("blue", "suitcase"),
        "Find the water bottle.": (None, "water bottle"),
        "Find the white cup.": ("white", "cup"),
        "Find the potted plant.": (None, "potted plant"),
        "Find the open laptop.": (None, "laptop"),
        "Find the yellow hard hat.": ("yellow", "hard hat"),
        "Find the orange traffic cone.": ("orange", "traffic cone"),
        "Find the stop sign.": (None, "stop sign"),
    }

    for transcript, (color, category) in expected.items():
        parsed = parser.parse(transcript)
        assert parsed.supported is True
        assert parsed.intent is not None
        assert parsed.intent.constraints["color"] == color
        assert parsed.intent.constraints["category"] == category
