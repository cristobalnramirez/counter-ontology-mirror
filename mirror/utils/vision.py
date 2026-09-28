"""
CLIP vision model wrapper.

Runs locally. No API calls. No data leaves your machine.
Uses open_clip for image embeddings and zero-shot classification.

CLIP requires descriptive sentence prompts, not single words.
"a photo of a cat" works. "cat" doesn't.
"""

import numpy as np
from PIL import Image

# Lazy-loaded model singletons
_model = None
_preprocess = None
_tokenizer = None


def _load_model():
    """Lazy-load CLIP model on first use."""
    global _model, _preprocess, _tokenizer
    if _model is not None:
        return

    import open_clip
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ViT-B/32 is a good balance of speed and quality
    _model, _, _preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    _tokenizer = open_clip.get_tokenizer("ViT-B-32")
    _model = _model.to(device)
    _model.eval()


def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def embed_image(image: Image.Image) -> np.ndarray:
    """Generate CLIP embedding for a PIL image. Returns 512-dim vector."""
    import torch

    _load_model()
    device = get_device()

    image_input = _preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = _model.encode_image(image_input)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)

    return embedding.cpu().numpy().flatten()


def embed_frame(frame: np.ndarray) -> np.ndarray:
    """Generate CLIP embedding for an OpenCV frame (BGR numpy array)."""
    import cv2
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    return embed_image(image)


def embed_text(text: str) -> np.ndarray:
    """Generate a CLIP text embedding in the same 512-dim space as embed_image.

    Uses the already-loaded ViT-B-32 tokenizer and text encoder. Text longer
    than CLIP's 77-token context is truncated by the tokenizer. Returns an
    L2-normalized vector.
    """
    return embed_texts([text])[0]


def embed_texts(texts: list[str]) -> np.ndarray:
    """Batch version of embed_text. Returns an (n, 512) L2-normalized array."""
    import torch

    _load_model()
    device = get_device()

    tokens = _tokenizer(list(texts)).to(device)  # truncates to 77 tokens
    with torch.no_grad():
        features = _model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu().numpy()


def zero_shot_scores(embedding: np.ndarray, prompts: dict[str, str] = None) -> dict:
    """Score an existing image-space embedding (e.g. a cluster centroid) against
    descriptive prompts. Returns label -> cosine similarity, highest first.
    """
    prompts = prompts or CONTENT_PROMPTS
    labels = list(prompts.keys())
    text_features = embed_texts(list(prompts.values()))
    v = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(v)
    if norm > 0:
        v = v / norm
    sims = text_features @ v
    order = np.argsort(-sims)
    return {labels[i]: float(sims[i]) for i in order}


def classify_frame(frame: np.ndarray, categories: list[str] = None) -> dict:
    """Zero-shot classify a frame against content categories.

    Categories should be full descriptive sentences for best results.
    Returns dict of category label -> confidence score.
    """
    import torch

    _load_model()
    device = get_device()

    if categories is None:
        categories = list(CONTENT_PROMPTS.values())
        labels = list(CONTENT_PROMPTS.keys())
    else:
        labels = categories

    import cv2
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    image_input = _preprocess(image).unsqueeze(0).to(device)

    text_inputs = _tokenizer(categories).to(device)

    with torch.no_grad():
        image_features = _model.encode_image(image_input)
        text_features = _model.encode_text(text_inputs)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # Use raw cosine similarity (not softmax) for better discrimination
        similarity = (image_features @ text_features.T).squeeze(0)
        # Temperature-scaled softmax for sharper distributions
        probs = (similarity * 100.0).softmax(dim=-1)

    scores = probs.cpu().numpy()
    return {label: float(score) for label, score in zip(labels, scores)}


def classify_frame_multi(frame: np.ndarray) -> dict:
    """Run multiple classification dimensions with descriptive prompts.

    Returns a richer tag structure than single-pass classification.
    """
    import cv2
    import torch

    _load_model()
    device = get_device()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    image_input = _preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        image_features = _model.encode_image(image_input)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    results = {}

    # Classify across each dimension using descriptive prompts
    for dimension, prompt_map in CLASSIFICATION_DIMENSIONS.items():
        labels = list(prompt_map.keys())
        prompts = list(prompt_map.values())
        text_inputs = _tokenizer(prompts).to(device)

        with torch.no_grad():
            text_features = _model.encode_text(text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            similarity = (image_features @ text_features.T).squeeze(0)
            probs = (similarity * 100.0).softmax(dim=-1)

        scores = {label: float(score) for label, score in zip(labels, probs.cpu().numpy())}
        results[dimension] = scores

    return results


def generate_tags(frame: np.ndarray) -> dict:
    """Generate structured content tags for a video frame.

    Uses multi-dimensional zero-shot classification with descriptive prompts.
    """
    dims = classify_frame_multi(frame)

    # Content type: top match and runner-up
    content = dims.get("content_type", {})
    sorted_content = sorted(content.items(), key=lambda x: -x[1])
    top_content = sorted_content[0][0] if sorted_content else "unknown"
    content_confidence = sorted_content[0][1] if sorted_content else 0

    # Mood
    mood = dims.get("mood", {})
    sorted_mood = sorted(mood.items(), key=lambda x: -x[1])
    top_mood = sorted_mood[0][0] if sorted_mood else "unknown"

    # Visual style
    style = dims.get("visual_style", {})
    sorted_style = sorted(style.items(), key=lambda x: -x[1])
    top_style = sorted_style[0][0] if sorted_style else "unknown"

    # People
    people = dims.get("people", {})
    sorted_people = sorted(people.items(), key=lambda x: -x[1])
    top_people = sorted_people[0][0] if sorted_people else "unknown"

    # Production
    production = dims.get("production", {})
    sorted_prod = sorted(production.items(), key=lambda x: -x[1])
    top_production = sorted_prod[0][0] if sorted_prod else "unknown"

    # Intent
    intent = dims.get("intent", {})
    sorted_intent = sorted(intent.items(), key=lambda x: -x[1])
    top_intent = sorted_intent[0][0] if sorted_intent else "unknown"

    # Topics above threshold (anything scoring > 15% in content)
    strong_topics = [k for k, v in sorted_content if v > 0.10][:5]

    return {
        "content_type": top_content,
        "content_confidence": round(content_confidence, 3),
        "mood": top_mood,
        "visual_style": top_style,
        "people": top_people,
        "production": top_production,
        "intent": top_intent,
        "strong_topics": strong_topics,
        "content_scores": {k: round(v, 3) for k, v in sorted_content[:8]},
        "mood_scores": {k: round(v, 3) for k, v in sorted_mood[:5]},
        "style_scores": {k: round(v, 3) for k, v in sorted_style[:5]},
        "people_scores": {k: round(v, 3) for k, v in sorted_people[:5]},
        "intent_scores": {k: round(v, 3) for k, v in sorted_intent[:5]},
    }


# --- Descriptive prompt templates ---
# CLIP was trained on image-caption pairs. Full sentences work dramatically
# better than single words. "a photo of a person dancing" >> "dance"

CONTENT_PROMPTS = {
    "dance": "a person dancing or doing choreography in a short video",
    "music": "a music performance, someone singing, playing an instrument, or a music video",
    "comedy": "a funny video, comedy skit, or someone telling jokes",
    "fitness": "a workout video, someone exercising, gym content, or fitness tutorial",
    "cooking": "someone cooking food, a recipe video, or food preparation",
    "fashion": "a fashion video showing outfits, clothing, style tips, or someone modeling clothes",
    "beauty": "a makeup tutorial, skincare routine, or beauty product demonstration",
    "politics": "political commentary, news discussion, protest footage, or political debate",
    "education": "an educational video, someone explaining a concept, tutorial, or lecture",
    "motivation": "a motivational speech, self-help content, or inspirational quote video",
    "travel": "travel footage, scenic landscapes, vacation content, or nature photography",
    "gaming": "video game footage, gameplay, gaming setup, or esports content",
    "art": "an artist creating artwork, painting, drawing, digital art, or creative process",
    "product": "a product review, unboxing video, or advertisement for a product",
    "relationships": "relationship advice, dating content, couple video, or romance",
    "pets": "cute animals, pets doing tricks, cat or dog videos",
    "sports": "sports highlights, athletic performance, or sports commentary",
    "meme": "an internet meme, shitpost, text overlay humor, or viral trend",
    "thirst_trap": "an attractive person posing, showing off their body, or thirst trap content",
    "spirituality": "meditation, prayer, spiritual practice, religious content, or philosophy",
    "technology": "technology review, coding, gadgets, or science content",
    "car": "cars, trucks, automotive content, car review, or driving footage",
    "asmr": "ASMR content, satisfying sounds, or calming sensory video",
    "drama": "interpersonal drama, storytime, gossip, or call-out video",
}

CLASSIFICATION_DIMENSIONS = {
    "content_type": CONTENT_PROMPTS,

    "mood": {
        "playful": "a lighthearted, playful, fun video with a cheerful vibe",
        "serious": "a serious, somber, or thoughtful video with heavy subject matter",
        "hype": "an energetic, exciting, hype video with fast editing and loud energy",
        "melancholic": "a sad, emotional, melancholic video with slow pacing",
        "aggressive": "an angry, confrontational, or aggressive video",
        "calm": "a calm, peaceful, relaxing, or meditative video",
        "chaotic": "a chaotic, random, unhinged, or absurdist video",
        "cringe": "an awkward, cringeworthy, or embarrassing video",
        "wholesome": "a wholesome, heartwarming, feel-good video",
    },

    "visual_style": {
        "lo-fi": "a low quality, grainy, amateur phone video with poor lighting",
        "polished": "a high production quality video with good lighting and editing",
        "text_heavy": "a video with lots of text overlays, captions, or text on screen",
        "face_cam": "a close-up of someone's face talking directly to the camera",
        "cinematic": "a cinematic video with dramatic camera angles and color grading",
        "screen_recording": "a screen recording of a phone, computer, or game",
        "slideshow": "a slideshow of photos or images with music",
    },

    "people": {
        "single_person": "one person alone in the video, solo content creator",
        "couple": "two people together, a couple or duo",
        "group": "a group of people, multiple friends, or crowd",
        "no_people": "no people visible, just objects, text, scenery, or animals",
    },

    "production": {
        "ugc": "user generated content, casual amateur video filmed on a phone",
        "professional": "professionally produced content with studio lighting and editing",
        "brand": "branded content, advertisement, or corporate marketing material",
        "repost": "a reposted or reused clip from another source, TV show, or movie",
    },

    "intent": {
        "entertain": "content made purely to entertain, get laughs, or go viral",
        "inform": "content made to teach something, share information, or explain",
        "sell": "content trying to sell a product, service, or promote a brand",
        "flex": "content showing off wealth, lifestyle, achievements, or status",
        "connect": "content sharing personal stories, vulnerability, or seeking community",
        "provoke": "content designed to provoke reactions, outrage, or controversy",
    },
}
