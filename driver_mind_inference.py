
from pathlib import Path
from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn as nn

from torchvision.models import (
    MobileNet_V3_Small_Weights,
    mobilenet_v3_small,
)


# ============================================================
# 1. PROJECT SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"

TASKS = ["drowsiness", "distraction", "gaze"]

BEHAVIOR_LABELS = [
    "change_gear",
    "drinking",
    "hair_and_makeup",
    "phonecall_left",
    "phonecall_right",
    "radio",
    "reach_backseat",
    "reach_side",
    "standstill_or_waiting",
    "talking_to_passenger",
    "texting_left",
    "texting_right",
]

DEFAULT_BEHAVIOR_INDICES = [
    0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11
]

SEQUENCE_LENGTH = 8
SAMPLE_FPS = 5
SEQUENCE_STRIDE = 4
IMAGE_SIZE = 224
BATCH_SIZE = 4

MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    dtype=torch.float32,
).view(1, 3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225],
    dtype=torch.float32,
).view(1, 3, 1, 1)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)

DEVICE_MEAN = MEAN.to(DEVICE)
DEVICE_STD = STD.to(DEVICE)

print(f"DRIVER MIND inference device: {DEVICE}")


# ============================================================
# 2. STL MODEL
# Exact architecture from train_stl_v5.py
# ============================================================

class DriverMindSTLV2(nn.Module):

    def __init__(self, task, pretrained=False):
        super().__init__()

        if task not in TASKS:
            raise ValueError(f"Unsupported task: {task}")

        self.task = task
        self.sequence_length = 8

        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained else None
        )

        backbone = mobilenet_v3_small(weights=weights)

        self.cnn = backbone.features
        self.pool = backbone.avgpool

        feature_dim = backbone.classifier[0].in_features

        self.position_embedding = nn.Parameter(
            torch.zeros(1, 8, feature_dim)
        )

        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=4,
            dim_feedforward=feature_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.temporal_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2,
            enable_nested_tensor=False,
        )

        self.shared_norm = nn.LayerNorm(feature_dim)
        self.head_dropout = nn.Dropout(0.2)

        if task == "drowsiness":
            output_dim = 1
        elif task == "gaze":
            output_dim = 2
        else:
            output_dim = 12

        self.task_head = nn.Linear(
            feature_dim,
            output_dim,
        )

    def forward(self, frames):

        if frames.ndim != 5:
            raise ValueError(
                f"Expected (B,T,C,H,W), received {tuple(frames.shape)}"
            )

        batch_size, time_steps, channels, height, width = frames.shape

        if time_steps != 8 or channels != 3:
            raise ValueError(
                "Expected 8 RGB frames per sequence."
            )

        frames = frames.reshape(
            batch_size * time_steps,
            channels,
            height,
            width,
        )

        features = self.cnn(frames)
        features = self.pool(features)
        features = torch.flatten(features, 1)

        features = features.reshape(
            batch_size,
            time_steps,
            -1,
        )

        features = features + self.position_embedding
        features = self.temporal_transformer(features)

        center_features = features[:, time_steps // 2, :]
        center_features = self.shared_norm(center_features)
        center_features = self.head_dropout(center_features)

        return self.task_head(center_features)


# ============================================================
# 3. MTL MODEL
# Exact architecture from train_mtl_7driver_v2.py
# ============================================================

class DriverMindMTLV3(nn.Module):

    def __init__(
        self,
        sequence_length=8,
        num_behavior_classes=12,
        pretrained=False,
    ):
        super().__init__()

        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained else None
        )

        backbone = mobilenet_v3_small(weights=weights)

        self.cnn = backbone.features
        self.pool = backbone.avgpool

        self.feature_dim = 576
        self.sequence_length = sequence_length
        self.frozen_block_count = 7

        for block in self.cnn[:self.frozen_block_count]:
            for parameter in block.parameters():
                parameter.requires_grad = False

        self.position_embedding = nn.Parameter(
            torch.zeros(1, sequence_length, self.feature_dim)
        )

        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.feature_dim,
            nhead=4,
            dim_feedforward=self.feature_dim * 2,
            dropout=0.15,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.temporal_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2,
            enable_nested_tensor=False,
        )

        self.temporal_projection = nn.Sequential(
            nn.Linear(
                self.feature_dim * 2,
                self.feature_dim,
            ),
            nn.GELU(),
            nn.Dropout(0.25),
        )

        self.shared_norm = nn.LayerNorm(self.feature_dim)

        self.drowsiness_head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(self.feature_dim, 1),
        )

        self.gaze_head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(self.feature_dim, 2),
        )

        self.behavior_head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(
                self.feature_dim,
                num_behavior_classes,
            ),
        )

    def train(self, mode=True):
        super().train(mode)

        for block in self.cnn[:self.frozen_block_count]:
            block.eval()

        return self

    def forward(self, frames):

        if frames.ndim != 5:
            raise ValueError(
                f"Expected (B,T,C,H,W), got {tuple(frames.shape)}"
            )

        batch_size, time_steps, channels, height, width = frames.shape

        if time_steps != self.sequence_length or channels != 3:
            raise ValueError(
                "Expected eight RGB frames per sequence."
            )

        images = frames.reshape(
            batch_size * time_steps,
            channels,
            height,
            width,
        )

        features = self.cnn(images)
        features = self.pool(features)
        features = torch.flatten(features, 1)

        features = features.reshape(
            batch_size,
            time_steps,
            self.feature_dim,
        )

        features = features + self.position_embedding

        temporal_features = self.temporal_transformer(features)

        centre_features = temporal_features[
            :, time_steps // 2, :
        ]

        mean_features = temporal_features.mean(dim=1)

        combined = torch.cat(
            [centre_features, mean_features],
            dim=1,
        )

        shared = self.temporal_projection(combined)
        shared = self.shared_norm(shared)

        return {
            "drowsiness": self.drowsiness_head(
                shared
            ).squeeze(-1),

            "gaze": self.gaze_head(shared),

            "distraction": self.behavior_head(shared),
        }


# ============================================================
# 4. CHECKPOINT LOADING
# Models are cached to avoid loading checkpoints repeatedly.
# ============================================================

def load_checkpoint(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location=DEVICE,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location=DEVICE,
        )

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint,
        )
    else:
        state_dict = checkpoint

    return checkpoint, state_dict


@lru_cache(maxsize=3)
def load_stl_model(task):

    path = (
        CHECKPOINT_DIR
        / f"driver_mind_stl_v5_{task}_best.pt"
    )

    checkpoint, state_dict = load_checkpoint(path)

    model = DriverMindSTLV2(
        task=task,
        pretrained=False,
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    print(f"Loaded and cached STL model: {task}")

    return model, checkpoint


@lru_cache(maxsize=1)
def load_mtl_model():

    path = (
        CHECKPOINT_DIR
        / "driver_mind_mtl_7driver_v2_best.pt"
    )

    checkpoint, state_dict = load_checkpoint(path)

    model = DriverMindMTLV3(
        sequence_length=8,
        num_behavior_classes=12,
        pretrained=False,
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    print("Loaded and cached MTL V2 model")

    return model, checkpoint


# ============================================================
# 5. VIDEO FRAME EXTRACTION
#
# Sequential decoding avoids repeatedly seeking to timestamps.
# Extracted frames are cached and reused by STL and MTL.
# ============================================================

@lru_cache(maxsize=1)
def _extract_video_frames_cached(
    video_path,
    modified_time,
    file_size,
):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open the uploaded video."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    if not fps or fps <= 0:
        cap.release()
        raise RuntimeError(
            "Could not determine the video's frame rate."
        )

    duration = (
        frame_count / fps
        if frame_count > 0
        else 0
    )

    if duration <= 0:
        cap.release()
        raise RuntimeError(
            "The uploaded video has no readable duration."
        )

    timestamps = np.arange(
        0,
        duration,
        1.0 / SAMPLE_FPS,
    )

    target_indices = np.rint(
        timestamps * fps
    ).astype(np.int64)

    frames = []
    actual_timestamps = []

    current_frame_index = -1
    success = True
    last_frame = None

    try:

        for target_index, timestamp in zip(
            target_indices,
            timestamps,
        ):

            # Read forward sequentially instead of seeking.
            while current_frame_index < target_index:

                success, frame = cap.read()

                if not success:
                    break

                current_frame_index += 1
                last_frame = frame

            if not success or last_frame is None:
                break

            # Resize only the sampled frames.
            frame = cv2.cvtColor(
                last_frame,
                cv2.COLOR_BGR2RGB,
            )

            frame = cv2.resize(
                frame,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )

            # Keep frames as uint8 to reduce memory usage.
            frames.append(frame)
            actual_timestamps.append(float(timestamp))

    finally:
        cap.release()

    if len(frames) < SEQUENCE_LENGTH:
        raise ValueError(
            "The video is too short for analysis. "
            "At least 8 sampled frames at 5 FPS are required."
        )

    frames = np.stack(frames, axis=0)

    # Shape: (N, C, H, W)
    frames = np.transpose(
        frames,
        (0, 3, 1, 2),
    ).copy()

    frames = torch.from_numpy(frames)

    print(
        f"Video frames extracted: {len(frames)} "
        f"at {SAMPLE_FPS} FPS"
    )

    return (
        frames,
        actual_timestamps,
        duration,
    )


def extract_video_frames(video_path):

    path = Path(video_path).resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"Video not found: {path}"
        )

    stat = path.stat()

    return _extract_video_frames_cached(
        str(path),
        stat.st_mtime_ns,
        stat.st_size,
    )


# ============================================================
# 6. CREATE TEMPORAL WINDOWS
#
# Windows are generated batch-by-batch during inference.
# This avoids creating a huge overlapping sequence tensor.
# ============================================================

def get_window_starts(number_of_frames):

    return list(
        range(
            0,
            number_of_frames - SEQUENCE_LENGTH + 1,
            SEQUENCE_STRIDE,
        )
    )


def get_centre_times(timestamps, window_starts):

    return [
        timestamps[start + SEQUENCE_LENGTH // 2]
        for start in window_starts
    ]


def prepare_batch(frames, batch_starts):

    offsets = torch.arange(SEQUENCE_LENGTH)

    starts = torch.tensor(
        batch_starts,
        dtype=torch.long,
    )

    indices = starts[:, None] + offsets[None, :]

    # Select only the frames needed for this batch.
    batch = frames[indices]

    # Convert uint8 RGB pixels to float32.
    batch = batch.to(
        DEVICE,
        dtype=torch.float32,
    )

    batch.div_(255.0)

    # Apply the same ImageNet normalisation.
    batch.sub_(DEVICE_MEAN)
    batch.div_(DEVICE_STD)

    return batch


# ============================================================
# 7. CONVERT MODEL OUTPUTS TO PROBABILITIES
# ============================================================

def stl_probabilities(task, logits):

    if task == "drowsiness":

        logits = logits.reshape(-1)

        two_class_logits = torch.stack(
            [
                torch.zeros_like(logits),
                logits,
            ],
            dim=1,
        )

        return torch.softmax(
            two_class_logits,
            dim=1,
        )

    if task == "gaze":

        return torch.softmax(
            logits,
            dim=1,
        )

    return torch.sigmoid(logits)


def mtl_probabilities(outputs):

    drowsiness_logits = outputs["drowsiness"].reshape(-1)

    drowsiness_logits = torch.stack(
        [
            torch.zeros_like(drowsiness_logits),
            drowsiness_logits,
        ],
        dim=1,
    )

    return {
        "drowsiness": torch.softmax(
            drowsiness_logits,
            dim=1,
        ),

        "gaze": torch.softmax(
            outputs["gaze"],
            dim=1,
        ),

        "distraction": torch.sigmoid(
            outputs["distraction"]
        ),
    }


# ============================================================
# 8. RUN MODEL ON VIDEO WINDOWS
#
# Only one batch of windows is moved to the device at a time.
# ============================================================

def predict_windows(
    model,
    frames,
    approach,
    task=None,
):

    window_starts = get_window_starts(len(frames))

    if not window_starts:
        raise ValueError(
            "Could not create valid temporal windows."
        )

    all_probabilities = []

    with torch.inference_mode():

        for start in range(
            0,
            len(window_starts),
            BATCH_SIZE,
        ):

            batch_starts = window_starts[
                start:start + BATCH_SIZE
            ]

            batch = prepare_batch(
                frames,
                batch_starts,
            )

            if approach == "stl":

                logits = model(batch)

                probabilities = stl_probabilities(
                    task,
                    logits,
                )

                all_probabilities.append(
                    probabilities.cpu()
                )

            else:

                outputs = model(batch)

                probabilities = mtl_probabilities(
                    outputs
                )

                all_probabilities.append({
                    name: values.cpu()
                    for name, values in probabilities.items()
                })

    if approach == "stl":

        return torch.cat(
            all_probabilities,
            dim=0,
        )

    return {
        task_name: torch.cat(
            [
                batch_output[task_name]
                for batch_output in all_probabilities
            ],
            dim=0,
        )
        for task_name in TASKS
    }


# ============================================================
# 9. FORMAT PREDICTIONS FOR THE STREAMLIT APP
# ============================================================

def format_task_result(
    task,
    probabilities,
    timestamps,
    behavior_indices=None,
):

    probabilities = probabilities.detach().cpu()

    mean_probabilities = probabilities.mean(dim=0)

    timeline = []

    if task == "drowsiness":

        labels = ["alert", "drowsy"]

        for index, row in enumerate(probabilities):

            predicted = int(
                torch.argmax(row).item()
            )

            timeline.append({
                "timestamp": round(timestamps[index], 2),
                "label": labels[predicted],
                "confidence": round(
                    float(row[predicted].item()),
                    4,
                ),
            })

        predicted = int(
            torch.argmax(mean_probabilities).item()
        )

        return {
            "label": labels[predicted],
            "confidence": float(
                mean_probabilities[predicted].item()
            ),
            "timeline": timeline,
        }

    if task == "gaze":

        labels = [
            "looking_road",
            "not_looking_road",
        ]

        for index, row in enumerate(probabilities):

            predicted = int(
                torch.argmax(row).item()
            )

            timeline.append({
                "timestamp": round(timestamps[index], 2),
                "label": labels[predicted],
                "confidence": round(
                    float(row[predicted].item()),
                    4,
                ),
            })

        predicted = int(
            torch.argmax(mean_probabilities).item()
        )

        return {
            "label": labels[predicted],
            "confidence": float(
                mean_probabilities[predicted].item()
            ),
            "timeline": timeline,
        }

    if behavior_indices is None:
        behavior_indices = DEFAULT_BEHAVIOR_INDICES

    selected_labels = [
        BEHAVIOR_LABELS[index]
        for index in behavior_indices
    ]

    selected_mean = mean_probabilities[
        behavior_indices
    ]

    selected_mask = selected_mean >= 0.5

    predicted_labels = [
        selected_labels[index]
        for index, passed in enumerate(selected_mask)
        if bool(passed)
    ]

    if predicted_labels:

        result_label = ", ".join(
            predicted_labels
        )

    else:

        result_label = (
            "No behaviour crossed the 0.5 threshold"
        )

    for index, row in enumerate(probabilities):

        window_labels = []

        for class_index in behavior_indices:

            if float(row[class_index].item()) >= 0.5:

                window_labels.append(
                    BEHAVIOR_LABELS[class_index]
                )

        timeline.append({
            "timestamp": round(timestamps[index], 2),
            "label": (
                ", ".join(window_labels)
                if window_labels
                else "No behaviour crossed threshold"
            ),
            "confidence": float(
                row[behavior_indices].max().item()
            ),
        })

    return {
        "label": result_label,
        "confidence": float(
            selected_mean.max().item()
        ),
        "timeline": timeline,
    }


# ============================================================
# 10. MAIN FUNCTION USED BY app.py
#
# The function name and return structure remain unchanged.
# ============================================================

def run_inference(video_path, approach):

    if approach not in ["STL V5", "MTL V2"]:

        raise ValueError(
            "Approach must be 'STL V5' or 'MTL V2'."
        )

    # Reuses cached video frames when the other approach
    # analyses the same uploaded video.
    frames, timestamps, duration = extract_video_frames(
        video_path
    )

    window_starts = get_window_starts(len(frames))

    centre_times = get_centre_times(
        timestamps,
        window_starts,
    )

    print(
        f"Running {approach}: "
        f"{len(frames)} sampled frames, "
        f"{len(window_starts)} temporal windows"
    )

    results = {}

    # --------------------------------------------------------
    # STL V5: Three independent task-specific models
    # --------------------------------------------------------

    if approach == "STL V5":

        for task in TASKS:

            model, _ = load_stl_model(task)

            probabilities = predict_windows(
                model,
                frames,
                approach="stl",
                task=task,
            )

            results[task] = format_task_result(
                task,
                probabilities,
                centre_times,
            )

    # --------------------------------------------------------
    # MTL V2: One shared model with three task heads
    # --------------------------------------------------------

    else:

        model, checkpoint = load_mtl_model()

        probabilities = predict_windows(
            model,
            frames,
            approach="mtl",
        )

        behavior_indices = DEFAULT_BEHAVIOR_INDICES

        if isinstance(checkpoint, dict):

            saved_indices = checkpoint.get(
                "trainable_behavior_indices"
            )

            if saved_indices:

                behavior_indices = [
                    int(index)
                    for index in saved_indices
                ]

        for task in TASKS:

            results[task] = format_task_result(
                task,
                probabilities[task],
                centre_times,
                behavior_indices=(
                    behavior_indices
                    if task == "distraction"
                    else None
                ),
            )

    print(f"Completed {approach} inference.")

    return results
