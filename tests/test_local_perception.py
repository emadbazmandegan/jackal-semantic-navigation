from __future__ import annotations

from pathlib import Path

from PIL import Image

from jackal_kg_agent.external_models import _apply_verification_guardrails, _parse_json_object
from jackal_kg_agent.models import ObjectCandidate, Pose
from jackal_kg_agent.perception import (
    LocalHybridPerceptionEngine,
    _category_color_component_reject_reason,
    _color_mask,
    _object_shape_score,
)


class FakeYolo:
    def detect(self, image_ref, *, query, crop_dir, robot_pose_map):
        crop = None
        if crop_dir is not None:
            crop = Path(crop_dir) / "crop.jpg"
            crop.write_bytes(Path(image_ref).read_bytes())
        return [
            ObjectCandidate(
                label="backpack",
                category="backpack",
                bbox_xyxy=[1, 2, 30, 40],
                confidence=0.7,
                model="yolo:test",
                image_crop_ref=str(crop) if crop is not None else None,
                map_pose=robot_pose_map,
            )
        ]


class FakeNanoOwl:
    available = True
    model_name = "fake-nanoowl"
    image_encoder_engine = "fake.engine"

    def __init__(self):
        self.load_calls = 0

    def load(self):
        self.load_calls += 1

    def detect(self, image_ref, *, query, crop_dir, robot_pose_map):
        crop = None
        if crop_dir is not None:
            crop = Path(crop_dir) / f"{Path(image_ref).stem}_nanoowl_crop.jpg"
            crop.write_bytes(Path(image_ref).read_bytes())
        return [
            ObjectCandidate(
                label=query,
                category="backpack",
                bbox_xyxy=[20, 25, 95, 110],
                confidence=0.62,
                model="nanoowl_trt:fake",
                image_crop_ref=str(crop) if crop is not None else None,
                map_pose=robot_pose_map,
                verification={
                    "status": "unverified",
                    "vlm_answer": None,
                    "nanoowl_score": 0.62,
                    "nanoowl_label": query,
                },
            )
        ]


class FakeColorAwareNanoOwl(FakeNanoOwl):
    def detect(self, image_ref, *, query, crop_dir, robot_pose_map):
        crop = None
        if crop_dir is not None:
            crop = Path(crop_dir) / f"{Path(image_ref).stem}_nanoowl_crop.jpg"
            crop.write_bytes(Path(image_ref).read_bytes())
        return [
            ObjectCandidate(
                label=query,
                category="backpack",
                bbox_xyxy=[20, 20, 80, 90],
                confidence=0.62,
                model="nanoowl_trt:fake",
                image_crop_ref=str(crop) if crop is not None else None,
                map_pose=robot_pose_map,
                verification={
                    "status": "unverified",
                    "vlm_answer": None,
                    "nanoowl_score": 0.62,
                    "query_color": "red",
                },
            )
        ]


class FakeCropOnlyYolo(FakeYolo):
    def detect(self, image_ref, *, query, crop_dir, robot_pose_map):
        if crop_dir is not None:
            return []
        return super().detect(
            image_ref,
            query=query,
            crop_dir=crop_dir,
            robot_pose_map=robot_pose_map,
        )


class EmptyYolo:
    def detect(self, image_ref, *, query, crop_dir, robot_pose_map):
        return []


class FakeRetriever:
    def score(self, query, image_refs):
        return [(str(path), 0.95) for path in image_refs]


class FakeVerifier:
    def verify(self, query, candidate, image_crop_ref=None):
        candidate.verification = {
            "status": "verified",
            "vlm_answer": {
                "is_target": True,
                "confidence": 0.91,
                "object_label": candidate.label,
                "attributes": candidate.attributes,
                "reason": "Fake verifier confirms the test target.",
            },
        }
        candidate.confidence = 0.91
        return candidate


class BrokenVerifier:
    def verify(self, query, candidate, image_crop_ref=None):
        raise RuntimeError("verifier boom")


def test_local_hybrid_perception_cascade_scores_and_verifies(tmp_path):
    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path,
        config={
            "engines": {
                "yolo": {"enabled": True},
                "siglip": {"enabled": True},
                "gemma4": {"enabled": True},
            },
            "confirmation": {
                "min_detector_score": 0.35,
                "min_embedding_score": 0.25,
                "min_fused_confidence": 0.80,
                "require_vlm_verification": True,
            },
        },
        frame_provider=lambda: b"fake-jpeg-bytes",
        yolo=FakeYolo(),
        retriever=FakeRetriever(),
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0))
    assert len(candidates) == 1
    assert candidates[0].confidence >= 0.8
    assert "color" not in candidates[0].attributes
    assert candidates[0].model == "yolo:test+siglip"

    verified = engine.verify_candidate("red backpack", candidates[0])
    assert verified.confirmed
    assert verified.confidence == 0.91


def test_nanoowl_tracker_requires_temporal_confirmation_before_vlm(tmp_path):
    image_path = tmp_path / "frame.jpg"
    Image.new("RGB", (160, 120), "gray").save(image_path)
    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "nanoowl": {"enabled": True, "min_confidence": 0.05},
                "yolo": {"enabled": False},
                "color_blob": {"enabled": False},
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "tracking": {
                "enabled": True,
                "min_hits": 2,
                "require_confirmed_tracks": True,
                "iou_threshold": 0.2,
                "smoothing_alpha": 0.5,
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.05,
                "min_fused_confidence": 0.10,
                "allow_full_frame_vlm": False,
            },
        },
        nanoowl=FakeNanoOwl(),
        yolo=EmptyYolo(),
        retriever=FakeRetriever(),
        verifier=FakeVerifier(),
    )

    first = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)
    second = engine.detect("red backpack", Pose(x=1.1, y=2.0), rgb_image_ref=image_path)

    assert first == []
    assert len(second) == 1
    assert second[0].model == "nanoowl_trt:fake"
    assert second[0].verification["track_confirmed"] is True
    assert second[0].attributes["track_id"].startswith("trk_")
    assert second[0].image_crop_ref is not None
    assert engine.last_diagnostics["tracking"]["after"] == 1


def test_nanoowl_candidates_keep_tracking_and_embedding_metadata(tmp_path):
    image_path = tmp_path / "frame.jpg"
    Image.new("RGB", (160, 120), "gray").save(image_path)
    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "nanoowl": {"enabled": True, "min_confidence": 0.05},
                "yolo": {"enabled": False},
                "color_blob": {"enabled": False},
                "siglip": {"enabled": True},
                "clip": {"enabled": False},
                "gemma4": {"enabled": True},
            },
            "tracking": {"enabled": True, "min_hits": 1, "smoothing_alpha": 0.5},
            "confirmation": {
                "require_vlm_verification": True,
                "min_detector_score": 0.05,
                "min_embedding_score": 0.20,
                "min_fused_confidence": 0.10,
                "allow_full_frame_vlm": False,
            },
        },
        nanoowl=FakeNanoOwl(),
        yolo=EmptyYolo(),
        retriever=FakeRetriever(),
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert len(candidates) == 1
    assert candidates[0].verification["nanoowl_score"] == 0.62
    assert candidates[0].verification["embedding_score"] == 0.95
    assert candidates[0].verification["track_confirmed"] is True
    verified = engine.verify_candidate("red backpack", candidates[0])
    assert verified.confirmed


def test_nanoowl_query_color_gate_rejects_wrong_color_crop(tmp_path):
    red_path = tmp_path / "red.jpg"
    black_path = tmp_path / "black.jpg"
    red = Image.new("RGB", (120, 90), "black")
    black = Image.new("RGB", (120, 90), "black")
    for x in range(35, 85):
        for y in range(22, 76):
            red.putpixel((x, y), (220, 20, 20))
            black.putpixel((x, y), (25, 25, 25))
    red.save(red_path)
    black.save(black_path)
    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "nanoowl": {
                    "enabled": True,
                    "query_color_check_enabled": True,
                    "query_color_min_area_ratio": 0.01,
                },
                "yolo": {"enabled": False},
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": True},
            },
            "tracking": {"enabled": False},
            "confirmation": {"min_detector_score": 0.05, "require_vlm_verification": True},
        },
        nanoowl=FakeColorAwareNanoOwl(),
        yolo=EmptyYolo(),
        verifier=FakeVerifier(),
    )

    red_candidates = engine.detect("red backpack", Pose(x=0.0, y=0.0), rgb_image_ref=red_path)
    black_candidates = engine.detect("red backpack", Pose(x=0.0, y=0.0), rgb_image_ref=black_path)

    assert len(red_candidates) == 1
    assert red_candidates[0].attributes["color"] == "red"
    assert black_candidates == []
    assert engine.last_diagnostics["nanoowl_color_rejected"][0]["ratio"] == 0.0
    assert engine.last_diagnostics["nanoowl_no_candidate_fallback"] == "skipped"


def test_local_hybrid_perception_records_verifier_errors(tmp_path):
    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path,
        config={
            "engines": {
                "yolo": {"enabled": False},
                "siglip": {"enabled": False},
                "gemma4": {"enabled": True},
            },
            "confirmation": {"require_vlm_verification": True},
        },
        frame_provider=lambda: None,
        yolo=FakeYolo(),
        retriever=FakeRetriever(),
        verifier=BrokenVerifier(),
    )
    candidate = ObjectCandidate(
        label="backpack",
        category="backpack",
        confidence=0.82,
        model="yolo:test",
        image_crop_ref=str(tmp_path / "crop.jpg"),
        map_pose=Pose(x=0.0, y=0.0),
    )

    verified = engine.verify_candidate("red backpack", candidate)

    assert not verified.confirmed
    assert verified.verification["status"] == "error"
    assert "verifier boom" in verified.verification["vlm_answer"]["reason"]


def test_local_hybrid_perception_without_frame_returns_empty_result(tmp_path):
    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path,
        config={"engines": {"yolo": {"enabled": False}, "siglip": {"enabled": False}}},
        frame_provider=lambda: None,
        yolo=FakeYolo(),
        retriever=FakeRetriever(),
        verifier=FakeVerifier(),
    )

    assert engine.detect("red backpack", Pose(x=0.0, y=0.0)) == []
    assert "No camera frame" in engine.last_diagnostics["errors"][0]


def test_gemma_json_parser_handles_fenced_nested_json():
    parsed = _parse_json_object(
        'model\n```json\n{"is_target": true, "confidence": 0.95, '
        '"attributes": {"color": "red"}, "reason": "match"}\n```'
    )

    assert parsed["is_target"] is True
    assert parsed["confidence"] == 0.95
    assert parsed["attributes"]["color"] == "red"


def test_backpack_vlm_guardrail_rejects_color_only_answer():
    guarded = _apply_verification_guardrails(
        "red backpack",
        {
            "is_target": True,
            "confidence": 0.91,
            "object_label": "red object",
            "attributes": {"color": "red"},
            "reason": "It is red.",
        },
    )

    assert guarded["is_target"] is False
    assert guarded["confidence"] <= 0.45
    assert "non-color cue" in guarded["reason"]


def test_backpack_vlm_guardrail_accepts_visual_backpack_cue():
    guarded = _apply_verification_guardrails(
        "red backpack",
        {
            "is_target": True,
            "confidence": 0.88,
            "object_label": "red backpack",
            "attributes": {"color": "red"},
            "reason": "The crop shows a red bag with shoulder straps and a handle.",
        },
    )

    assert guarded["is_target"] is True
    assert guarded["confidence"] == 0.88


def test_backpack_vlm_guardrail_accepts_simulated_shape_cue():
    guarded = _apply_verification_guardrails(
        "red backpack",
        {
            "is_target": True,
            "confidence": 0.95,
            "object_label": "red backpack",
            "attributes": {"color": "red"},
            "reason": "The image shows a red object that resembles a backpack with a distinct shape.",
        },
    )

    assert guarded["is_target"] is True
    assert guarded["confidence"] == 0.95


def test_backpack_vlm_guardrail_rejects_target_label_with_color_only_reason():
    guarded = _apply_verification_guardrails(
        "red backpack",
        {
            "is_target": True,
            "confidence": 0.95,
            "object_label": "red backpack",
            "attributes": {"color": "red"},
            "reason": "The target is red.",
        },
    )

    assert guarded["is_target"] is False
    assert guarded["confidence"] <= 0.45


def test_open_vocab_color_target_guardrail_requires_object_cue():
    guarded = _apply_verification_guardrails(
        "yellow hard hat",
        {
            "is_target": True,
            "confidence": 0.92,
            "object_label": "yellow object",
            "attributes": {"color": "yellow"},
            "reason": "It is yellow.",
        },
    )

    assert guarded["is_target"] is False
    assert guarded["confidence"] <= 0.45


def test_open_vocab_color_target_guardrail_accepts_category_cue():
    guarded = _apply_verification_guardrails(
        "yellow hard hat",
        {
            "is_target": True,
            "confidence": 0.86,
            "object_label": "yellow hard hat",
            "attributes": {"color": "yellow"},
            "reason": "The crop shows a helmet-like dome with a brim and center ridge.",
        },
    )

    assert guarded["is_target"] is True
    assert guarded["confidence"] == 0.86


def test_open_vocab_color_target_guardrail_accepts_shaped_like_target():
    guarded = _apply_verification_guardrails(
        "yellow hard hat",
        {
            "is_target": True,
            "confidence": 0.95,
            "object_label": "yellow hard hat",
            "attributes": {"color": "yellow"},
            "reason": "The image clearly shows a prominent yellow object shaped like a hard hat.",
        },
    )

    assert guarded["is_target"] is True
    assert guarded["confidence"] == 0.95


def test_traffic_cone_guardrail_rejects_orange_shape_without_floor_or_stripe_cue():
    guarded = _apply_verification_guardrails(
        "orange traffic cone",
        {
            "is_target": True,
            "confidence": 0.9,
            "object_label": "orange traffic cone",
            "attributes": {"color": "orange"},
            "reason": "The image shows an orange cone-like object in the upper center.",
        },
    )

    assert guarded["is_target"] is False
    assert guarded["confidence"] <= 0.45


def test_traffic_cone_guardrail_accepts_floor_base_or_stripe_cue():
    guarded = _apply_verification_guardrails(
        "orange traffic cone",
        {
            "is_target": True,
            "confidence": 0.9,
            "object_label": "orange traffic cone",
            "attributes": {"color": "orange"},
            "reason": "The crop shows an upright orange cone on the floor with a white stripe and base.",
        },
    )

    assert guarded["is_target"] is True
    assert guarded["confidence"] == 0.9


def test_colored_suitcase_guardrail_rejects_label_without_structure():
    guarded = _apply_verification_guardrails(
        "blue suitcase",
        {
            "is_target": True,
            "confidence": 0.95,
            "object_label": "blue suitcase",
            "attributes": {"color": "blue"},
            "reason": "A blue object resembling a suitcase is visible.",
        },
    )

    assert guarded["is_target"] is False
    assert guarded["confidence"] <= 0.45


def test_colored_suitcase_guardrail_accepts_structural_cues():
    guarded = _apply_verification_guardrails(
        "blue suitcase",
        {
            "is_target": True,
            "confidence": 0.87,
            "object_label": "blue suitcase",
            "attributes": {"color": "blue"},
            "reason": "The crop shows an upright rectangular rolling case with wheels.",
        },
    )

    assert guarded["is_target"] is True
    assert guarded["confidence"] == 0.87


def test_color_blob_sanity_detector_finds_red_region(tmp_path):
    image_path = tmp_path / "red_box.jpg"
    image = Image.new("RGB", (120, 80), "black")
    for x in range(35, 85):
        for y in range(20, 65):
            image.putpixel((x, y), (220, 20, 20))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {"enabled": True, "min_area_ratio": 0.001},
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)
    assert len(candidates) == 1
    assert candidates[0].model == "color_blob_sanity"
    assert candidates[0].attributes["color"] == "red"
    assert candidates[0].bbox_xyxy[0] <= 35

    verified = engine.verify_candidate("red backpack", candidates[0])
    assert verified.confirmed


def test_color_blob_sanity_detector_finds_shaded_white_cup(tmp_path):
    image_path = tmp_path / "white_cup.jpg"
    image = Image.new("RGB", (320, 220), "black")
    for x in range(80, 130):
        for y in range(94, 128):
            image.putpixel((x, y), (148, 149, 143))
    for x in range(130, 146):
        for y in range(102, 122):
            if (
                x in range(130, 136)
                or x in range(140, 146)
                or y in range(102, 108)
                or y in range(116, 122)
            ):
                image.putpixel((x, y), (148, 149, 143))
    for x in range(70, 150):
        for y in range(132, 137):
            image.putpixel((x, y), (88, 88, 84))
    for x in range(225, 245):
        for y in range(105, 116):
            image.putpixel((x, y), (210, 210, 205))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.0001,
                    "require_object_shape": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
    )

    candidates = engine.detect("white cup", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert len(candidates) >= 1
    assert candidates[0].attributes["color"] == "white"
    assert candidates[0].bbox_xyxy[0] <= 80
    assert candidates[0].bbox_xyxy[2] >= 145


def test_category_color_proposal_finds_potted_plant_without_explicit_color(tmp_path):
    image_path = tmp_path / "potted_plant.jpg"
    image = Image.new("RGB", (320, 220), "gray")
    for x in range(120, 165):
        for y in range(118, 178):
            image.putpixel((x, y), (118, 58, 20))
    for x in range(92, 196):
        for y in range(48, 126):
            if ((x - 144) ** 2) / 54**2 + ((y - 86) ** 2) / 40**2 <= 1:
                image.putpixel((x, y), (20, 180, 45))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.0001,
                    "require_object_shape": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
    )

    candidates = engine.detect("potted plant", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert len(candidates) == 1
    assert candidates[0].label == "potted plant"
    assert candidates[0].category == "potted plant"
    assert candidates[0].attributes["color"] == "green"


def test_category_color_proposal_uses_blue_laptop_screen_not_black_floor(tmp_path):
    image_path = tmp_path / "open_laptop.jpg"
    image = Image.new("RGB", (320, 220), (165, 165, 160))
    for x in range(0, 320, 22):
        for y in range(170, 220, 18):
            for dx in range(0, 9):
                for dy in range(0, 7):
                    if x + dx < 320 and y + dy < 220:
                        image.putpixel((x + dx, y + dy), (28, 28, 28))
    for x in range(96, 226):
        for y in range(60, 134):
            image.putpixel((x, y), (18, 100, 238))
    for x in range(82, 240):
        for y in range(136, 168):
            image.putpixel((x, y), (24, 26, 30))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.0001,
                    "require_object_shape": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
    )

    candidates = engine.detect("open laptop", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert len(candidates) == 1
    assert candidates[0].label == "laptop"
    assert candidates[0].category == "laptop"
    assert candidates[0].attributes["color"] == "blue"
    assert candidates[0].bbox_xyxy[1] < 150


def test_blue_laptop_screen_can_be_side_clipped_for_vlm_review(tmp_path):
    image_path = tmp_path / "side_clipped_laptop.jpg"
    image = Image.new("RGB", (320, 220), (150, 150, 145))
    for x in range(0, 94):
        for y in range(82, 146):
            image.putpixel((x, y), (18, 100, 238))
    for x in range(0, 118):
        for y in range(148, 170):
            image.putpixel((x, y), (25, 27, 31))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.0001,
                    "require_object_shape": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": True},
            },
            "confirmation": {
                "require_vlm_verification": True,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("open laptop", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert len(candidates) == 1
    assert candidates[0].attributes["color"] == "blue"
    assert candidates[0].bbox_xyxy[0] == 0


def test_orange_traffic_cone_proposal_handles_small_cone_fragments(tmp_path):
    image_path = tmp_path / "traffic_cone.jpg"
    image = Image.new("RGB", (320, 220), (150, 150, 145))
    for y in range(70, 150):
        half_width = max(4, int((150 - y) * 0.28))
        for x in range(160 - half_width, 160 + half_width):
            if (y // 11) % 3 == 0:
                image.putpixel((x, y), (235, 235, 225))
            else:
                image.putpixel((x, y), (230, 105, 8))
    for x in range(138, 183):
        for y in range(150, 164):
            image.putpixel((x, y), (24, 24, 24))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.00008,
                    "require_object_shape": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": True},
            },
            "confirmation": {
                "require_vlm_verification": True,
                "min_detector_score": 0.04,
                "min_fused_confidence": 0.24,
            },
        },
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("orange traffic cone", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert len(candidates) == 1
    assert candidates[0].confidence >= 0.72
    assert candidates[0].attributes["color"] == "orange"


def test_orange_traffic_cone_filter_rejects_tall_warehouse_post():
    reason = _category_color_component_reject_reason(
        [290, 0, 326, 220],
        640,
        480,
        category="traffic cone",
        color="orange",
        area_ratio=0.025,
    )

    assert reason == "orange_component_cut_off_like_overhead_beam"


def test_orange_traffic_cone_filter_rejects_hanging_column_not_on_floor():
    reason = _category_color_component_reject_reason(
        [298, 55, 425, 266],
        640,
        480,
        category="traffic cone",
        color="orange",
        area_ratio=0.054,
    )

    assert reason == "orange_component_not_on_floor_for_traffic_cone"


def test_color_blob_rejects_tall_red_structures_and_keeps_object_component(tmp_path):
    image_path = tmp_path / "red_column_and_bag.jpg"
    image = Image.new("RGB", (200, 140), "black")
    for x in range(15, 28):
        for y in range(0, 140):
            image.putpixel((x, y), (180, 20, 15))
    for x in range(120, 160):
        for y in range(62, 116):
            image.putpixel((x, y), (220, 18, 18))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.0008,
                    "max_components": 3,
                    "require_object_shape": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert len(candidates) == 1
    assert engine.last_diagnostics["color_blob"]["accepted"][0]["raw_bbox_xyxy"][0] >= 100
    assert engine.last_diagnostics["color_blob"]["rejected"][0]["reason"]


def test_color_blob_rejects_tiny_edge_strip_even_when_shape_filter_is_relaxed(tmp_path):
    image_path = tmp_path / "red_edge_strip.jpg"
    image = Image.new("RGB", (320, 180), "black")
    for x in range(235, 237):
        for y in range(0, 80):
            image.putpixel((x, y), (220, 18, 18))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.0001,
                    "require_object_shape": False,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert candidates == []
    rejected = engine.last_diagnostics["color_blob"]["rejected"]
    assert rejected[0]["reason"] == "component_too_narrow"


def test_color_blob_rejects_red_stop_sign_pole_for_backpack_query(tmp_path):
    image_path = tmp_path / "stop_sign_crop.jpg"
    image = Image.new("RGB", (320, 240), "gray")
    for x in range(122, 128):
        for y in range(82, 180):
            image.putpixel((x, y), (205, 12, 12))
    for x in range(136, 156):
        for y in range(94, 121):
            image.putpixel((x, y), (230, 18, 18))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.0001,
                    "require_object_shape": True,
                    "reject_sign_poles": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert candidates == []
    reasons = {item["reason"] for item in engine.last_diagnostics["color_blob"]["rejected"]}
    assert "near_red_sign_pole_component" in reasons


def test_color_blob_rejects_stacked_wall_sign_fragments_for_backpack_query(tmp_path):
    image_path = tmp_path / "wall_sign_fragments.jpg"
    image = Image.new("RGB", (640, 480), "gray")
    for x in range(421, 499):
        for y in range(0, 127):
            image.putpixel((x, y), (170, 5, 5))
    for x in range(440, 483):
        for y in range(246, 343):
            image.putpixel((x, y), (190, 8, 8))
    for x in range(595, 601):
        for y in range(251, 383):
            image.putpixel((x, y), (190, 8, 8))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.00008,
                    "require_object_shape": True,
                    "reject_sign_poles": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert candidates == []
    reasons = {item["reason"] for item in engine.last_diagnostics["color_blob"]["rejected"]}
    assert "red_component_cut_off_top_like_wall_sign" in reasons
    assert "stacked_red_sign_panel_component" in reasons


def test_color_blob_clusters_fragmented_red_backpack_when_vlm_enabled(tmp_path):
    image_path = tmp_path / "fragmented_backpack.jpg"
    image = Image.new("RGB", (640, 480), "gray")
    for x in range(238, 289):
        for y in range(245, 316):
            image.putpixel((x, y), (180, 5, 5))
    for x in range(236, 289):
        for y in range(123, 199):
            image.putpixel((x, y), (190, 8, 8))
    for x in range(332, 394):
        for y in range(143, 200):
            image.putpixel((x, y), (170, 7, 7))
    for x in range(355, 394):
        for y in range(243, 303):
            image.putpixel((x, y), (185, 8, 8))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.00008,
                    "require_object_shape": True,
                    "reject_sign_poles": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": True},
            },
            "confirmation": {
                "require_vlm_verification": True,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert len(candidates) == 1
    assert candidates[0].model == "color_blob_cluster_sanity"
    accepted = engine.last_diagnostics["color_blob"]["accepted"][0]
    assert accepted["cluster_component_count"] == 4


def test_color_blob_candidates_can_be_refined_by_yolo_on_crop(tmp_path):
    image_path = tmp_path / "fragmented_backpack.jpg"
    image = Image.new("RGB", (640, 480), "gray")
    for x in range(238, 289):
        for y in range(245, 316):
            image.putpixel((x, y), (180, 5, 5))
    for x in range(236, 289):
        for y in range(123, 199):
            image.putpixel((x, y), (190, 8, 8))
    for x in range(332, 394):
        for y in range(143, 200):
            image.putpixel((x, y), (170, 7, 7))
    for x in range(355, 394):
        for y in range(243, 303):
            image.putpixel((x, y), (185, 8, 8))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": True},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.00008,
                    "require_object_shape": True,
                    "reject_sign_poles": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": True},
            },
            "confirmation": {
                "require_vlm_verification": True,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
        yolo=FakeCropOnlyYolo(),
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert len(candidates) == 1
    assert candidates[0].model == "color_blob_cluster_sanity+yolo:test"
    assert candidates[0].label == "red backpack"
    assert candidates[0].category == "backpack"
    assert candidates[0].verification["yolo_refinement"]["label"] == "backpack"


def test_color_blob_candidates_can_require_yolo_refinement(tmp_path, monkeypatch):
    monkeypatch.setenv("JACKAL_REQUIRE_YOLO_REFINEMENT_FOR_COLOR_CANDIDATES", "1")
    image_path = tmp_path / "fragmented_backpack.jpg"
    image = Image.new("RGB", (640, 480), "gray")
    for x in range(238, 289):
        for y in range(245, 316):
            image.putpixel((x, y), (180, 5, 5))
    for x in range(332, 394):
        for y in range(143, 200):
            image.putpixel((x, y), (170, 7, 7))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": True},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.00008,
                    "require_object_shape": True,
                    "reject_sign_poles": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": True},
            },
            "confirmation": {
                "require_vlm_verification": True,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
        yolo=EmptyYolo(),
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert candidates == []
    assert engine.last_diagnostics["color_blob_yolo_required_filter"] == {
        "before": 1,
        "after": 0,
    }


def test_non_backpack_color_blob_does_not_require_yolo_refinement_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("JACKAL_REQUIRE_YOLO_REFINEMENT_FOR_COLOR_CANDIDATES", "1")
    image_path = tmp_path / "blue_suitcase.jpg"
    image = Image.new("RGB", (320, 240), "gray")
    for x in range(120, 200):
        for y in range(80, 190):
            image.putpixel((x, y), (20, 40, 210))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": True},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.00008,
                    "require_object_shape": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": True},
            },
            "confirmation": {
                "require_vlm_verification": True,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
        yolo=EmptyYolo(),
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("blue suitcase", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert len(candidates) == 1
    assert candidates[0].model == "color_blob_sanity"


def test_tiny_suitcase_color_sliver_is_rejected_before_vlm(tmp_path, monkeypatch):
    monkeypatch.setenv("JACKAL_REQUIRE_YOLO_REFINEMENT_FOR_COLOR_CANDIDATES", "1")
    image_path = tmp_path / "tiny_blue_sliver.jpg"
    image = Image.new("RGB", (640, 480), "gray")
    for x in range(349, 361):
        for y in range(225, 250):
            image.putpixel((x, y), (20, 40, 210))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": True},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.00008,
                    "require_object_shape": True,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": True},
            },
            "confirmation": {
                "require_vlm_verification": True,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
        yolo=EmptyYolo(),
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("blue suitcase", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert candidates == []
    reasons = {item["reason"] for item in engine.last_diagnostics["color_blob"]["rejected"]}
    assert "color_component_too_small_for_suitcase" in reasons


def test_yellow_mask_rejects_muted_warehouse_rack_yellow():
    import numpy as np

    array = np.array([[[139, 118, 67], [240, 184, 16]]], dtype="int16")

    mask = _color_mask(array, "yellow")

    assert bool(mask[0, 0]) is False
    assert bool(mask[0, 1]) is True


def test_hard_hat_rejects_large_cutoff_yellow_rack_component():
    reason = _category_color_component_reject_reason(
        [490, 96, 640, 260],
        640,
        480,
        category="hard hat",
        color="yellow",
        area_ratio=0.03952,
    )

    assert reason == "yellow_component_cut_off_like_warehouse_rack"


def test_hard_hat_shape_prefers_compact_wide_components():
    accepted = _object_shape_score([210, 180, 310, 235], 640, 480, "hard hat")
    rejected = _object_shape_score([490, 0, 640, 260], 640, 480, "hard hat")

    assert accepted["rejected"] is False
    assert accepted["score"] > 0.6
    assert rejected["rejected"] is True


def test_yolo_candidates_for_color_query_must_match_color(tmp_path):
    image_path = tmp_path / "brown_box.jpg"
    image = Image.new("RGB", (160, 120), (150, 115, 70))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": True},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.0001,
                    "allow_color_query_full_frame_fallback": False,
                },
                "siglip": {"enabled": False},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
        yolo=FakeYolo(),
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert candidates == []
    assert engine.last_diagnostics["yolo_color_rejected"][0]["label"] == "backpack"


def test_color_query_without_matching_color_skips_full_frame_fallback(tmp_path):
    image_path = tmp_path / "black_backpack.jpg"
    image = Image.new("RGB", (160, 120), "gray")
    for x in range(55, 105):
        for y in range(35, 95):
            image.putpixel((x, y), (20, 20, 20))
    image.save(image_path)

    engine = LocalHybridPerceptionEngine(
        data_dir=tmp_path / "run",
        config={
            "engines": {
                "yolo": {"enabled": False},
                "color_blob": {
                    "enabled": True,
                    "min_area_ratio": 0.0001,
                    "allow_color_query_full_frame_fallback": False,
                },
                "siglip": {"enabled": True},
                "clip": {"enabled": False},
                "gemma4": {"enabled": False},
            },
            "confirmation": {
                "require_vlm_verification": False,
                "min_detector_score": 0.25,
                "min_fused_confidence": 0.30,
            },
        },
        retriever=FakeRetriever(),
        verifier=FakeVerifier(),
    )

    candidates = engine.detect("red backpack", Pose(x=1.0, y=2.0), rgb_image_ref=image_path)

    assert candidates == []
    assert engine.last_diagnostics["color_query_full_frame_fallback"] == "skipped"
