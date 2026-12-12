from PIL import Image

from jackal_kg_agent.external_models import _write_crop, _yolo_label_matches_query
from jackal_kg_agent.models import ObjectCandidate


def test_yolo_bag_family_labels_can_propose_backpack_targets():
    assert _yolo_label_matches_query("backpack", "red backpack")
    assert _yolo_label_matches_query("suitcase", "red backpack")
    assert _yolo_label_matches_query("handbag", "find my red bag")


def test_yolo_bag_family_does_not_match_unrelated_targets():
    assert not _yolo_label_matches_query("suitcase", "blue mug")
    assert not _yolo_label_matches_query("train", "red backpack")


def test_yolo_closed_set_synonyms_can_propose_common_targets():
    assert _yolo_label_matches_query("cup", "blue mug")
    assert _yolo_label_matches_query("bottle", "water bottle")
    assert _yolo_label_matches_query("potted plant", "green plant")
    assert _yolo_label_matches_query("laptop", "open computer")
    assert _yolo_label_matches_query("stop sign", "find the stop sign")


def test_yolo_known_classes_do_not_claim_open_vocab_targets():
    assert not _yolo_label_matches_query("cup", "yellow hard hat")
    assert not _yolo_label_matches_query("bottle", "orange traffic cone")


def test_yolo_crop_writer_uses_original_image_coordinates(tmp_path, monkeypatch):
    monkeypatch.setenv("JACKAL_VLM_IMAGE_MAX_SIDE", "256")
    image_path = tmp_path / "frame.jpg"
    image = Image.new("RGB", (640, 480), "gray")
    for x in range(350, 430):
        for y in range(120, 220):
            image.putpixel((x, y), (220, 10, 10))
    image.save(image_path)
    candidate = ObjectCandidate(
        label="stop sign",
        category="stop sign",
        bbox_xyxy=[350, 120, 430, 220],
        confidence=0.9,
        model="yolo:test",
    )

    crop_path = _write_crop(image_path, tmp_path / "crops", candidate)
    crop = Image.open(crop_path).convert("RGB")

    assert crop.size == (80, 100)
    pixels = crop.get_flattened_data() if hasattr(crop, "get_flattened_data") else crop.getdata()
    red_pixels = sum(1 for r, g, b in pixels if r > 180 and g < 60 and b < 60)
    assert red_pixels > 0.95 * crop.size[0] * crop.size[1]


def test_yolo_crop_writer_can_pad_small_detector_boxes(tmp_path, monkeypatch):
    monkeypatch.setenv("JACKAL_YOLO_CROP_PADDING", "0.5")
    monkeypatch.setenv("JACKAL_YOLO_CROP_MIN_PADDING_PX", "24")
    image_path = tmp_path / "frame.jpg"
    image = Image.new("RGB", (160, 120), "gray")
    for x in range(70, 82):
        for y in range(40, 76):
            image.putpixel((x, y), (20, 120, 180))
    image.save(image_path)
    candidate = ObjectCandidate(
        label="bottle",
        category="bottle",
        bbox_xyxy=[70, 40, 82, 76],
        confidence=0.9,
        model="yolo:test",
    )

    crop_path = _write_crop(image_path, tmp_path / "crops", candidate)
    crop = Image.open(crop_path).convert("RGB")

    assert crop.size == (60, 84)
