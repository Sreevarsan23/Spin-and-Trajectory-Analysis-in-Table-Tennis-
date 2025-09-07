"""
Spin and Trajectory Analysis in Table Tennis using Deep Learning
File: spin_trajectory_cnn_lstm.py
Date: Apr '25 (based on your project summary)

Purpose:
 - Given short stroke videos and labels (spin type & direction), extract pose/hand features,
   compute motion features (e.g., wrist/racket velocities), and train a CNN-LSTM model to
   classify spin and direction.
 - Comments in the code explain the steps and the reasoning.

Assumptions / Data layout:
 - You have a folder `data/videos/` containing one video file per stroke, named with a unique id,
   e.g., "stroke_0001.mp4", "stroke_0002.mp4", ...
 - You have a CSV labels file `data/labels.csv` with columns:
       video_id, spin_label, direction_label
   where spin_label is categorical (e.g., 'topspin', 'backspin', 'sidespin', 'no_spin')
   and direction_label is categorical (e.g., 'left', 'right', 'forward', 'backward')
 - Example rows:
       stroke_0001,topspin,left
       stroke_0002,backspin,right
 - Videos are short clips centered on the stroke; frame rate is variable but we will sample at FPS target.
 - If you used specialized equipment for racket tip annotation, you can augment the pipeline to consume that.

Dependencies:
 pip install opencv-python mediapipe tensorflow pandas numpy scikit-learn matplotlib

Notes:
 - Mediapipe provides fast pose & hand landmark detection and is sufficient for wrist/racket proxies.
 - For highest accuracy, replace the simple racket-speed proxy with a custom detector for racket tip.
 - This script aims to be readable and instructive; for production, you may want to
   use tf.data optimizations, mixed precision, and distributed training.
"""

import os
import cv2
import math
import random
import numpy as np
import pandas as pd
from glob import glob
from tqdm import tqdm

# Try imports and provide helpful error messages
try:
    import mediapipe as mp
except Exception as e:
    raise ImportError("mediapipe is required. Install with: pip install mediapipe") from e

try:
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Dense, LSTM, TimeDistributed, GlobalAveragePooling2D, Dropout, BatchNormalization
    from tensorflow.keras.layers import Conv2D, MaxPool2D, Flatten
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
except Exception as e:
    raise ImportError("tensorflow is required. Install with: pip install tensorflow") from e

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# -----------------------
# Config / Hyperparams
# -----------------------
VIDEO_DIR = "data/videos"
LABELS_CSV = "data/labels.csv"  # columns: video_id, spin_label, direction_label
TARGET_FPS = 20                  # unify frame rate by sampling (not re-encoding)
MAX_SEQ_LEN = 40                 # max number of frames per sequence (pad/truncate to this)
IMG_SIZE = (128, 128)            # frame size for CNN backbone (small for speed)
BATCH_SIZE = 16
EPOCHS = 40
RANDOM_SEED = 42
MODEL_SAVE_PATH = "models/cnn_lstm_spin_direction.h5"

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# -----------------------
# Utilities: Video -> frames
# -----------------------
def sample_video_frames(video_path, target_fps=TARGET_FPS, max_frames=MAX_SEQ_LEN, img_size=IMG_SIZE):
    """
    Read a video, sample frames approximately at target_fps (by skipping frames),
    resize them to img_size, and return as a list of BGR frames (numpy arrays).
    This function does not re-encode the video; it simply skips frames for speed.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video {video_path}")
    # original fps may be float; handle gracefully
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    orig_fps = orig_fps if orig_fps > 0 else target_fps  # fallback

    # compute frame step
    step = max(1, int(round(orig_fps / target_fps)))
    frames = []
    idx = 0
    read_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            # convert BGR to RGB for mediapipe? we'll keep BGR for CV but convert when needed.
            frame_resized = cv2.resize(frame, img_size)
            frames.append(frame_resized)
            read_count += 1
            if read_count >= max_frames:
                break
        idx += 1
    cap.release()
    # If fewer frames than max_frames, we'll pad later (with zeros)
    return frames

# -----------------------
# Mediapipe: pose and hands extraction
# -----------------------
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands

def extract_keypoints_from_frames(frames, use_pose=True, use_hands=True):
    """
    Given a list of BGR frames, run MediaPipe pose & hand models and extract normalized keypoints.
    Returns:
      - keypoints_seq: numpy array shape (num_frames, feature_dim)
      - aux_images: (optional) here we don't return images to save memory
    Explanation of features:
      - Pose landmarks: 33 points with (x,y,z,visibility) from Mediapipe Pose
      - Hand landmarks: 21 points per hand
      - We will include both hands if present; otherwise zeros.
      - We also compute a simple 'racket-speed' proxy as speed of wrist keypoint.
    Notes:
      - Coordinates from Mediapipe are normalized to [0,1] relative to image.
      - We will center-normalize keypoints relative to the hip or torso center to remove translation.
    """
    # Initialize mediapipe instances (with static_image_mode=False for speed)
    pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)

    seq_kps = []
    prev_wrist = None

    for frame in frames:
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        pose_res = pose.process(img_rgb)
        hands_res = hands.process(img_rgb)

        # Default empty arrays
        pose_flat = np.zeros(33 * 4)  # x,y,z,visibility
        left_hand_flat = np.zeros(21 * 3)  # x,y,z
        right_hand_flat = np.zeros(21 * 3)

        # Extract pose landmarks if available
        if pose_res.pose_landmarks:
            pts = []
            for lm in pose_res.pose_landmarks.landmark:
                pts.append([lm.x, lm.y, lm.z, lm.visibility])
            pose_flat = np.array(pts).flatten()
        # Extract hands
        if hands_res.multi_hand_landmarks and hands_res.multi_handedness:
            # hands_res.multi_handedness gives LEFT/RIGHT ordering for each hand detected
            for i, hand_landmark in enumerate(hands_res.multi_hand_landmarks):
                # find handedness label (LEFT or RIGHT)
                label = hands_res.multi_handedness[i].classification[0].label
                pts = []
                for lm in hand_landmark.landmark:
                    pts.append([lm.x, lm.y, lm.z])
                if label == 'Left':
                    left_hand_flat = np.array(pts).flatten()
                else:
                    right_hand_flat = np.array(pts).flatten()

        # Compute wrist-based racket-speed proxy (use right wrist if present, else left)
        # Mediapipe pose landmark indices: 15 = right_wrist, 16 = left_wrist
        wrist_x, wrist_y = None, None
        if pose_res.pose_landmarks:
            lm_list = pose_res.pose_landmarks.landmark
            # prefer right wrist (15)
            if len(lm_list) > 16 and lm_list[15].visibility > 0.2:
                wrist_x, wrist_y = lm_list[15].x * w, lm_list[15].y * h
            elif len(lm_list) > 16 and lm_list[16].visibility > 0.2:
                wrist_x, wrist_y = lm_list[16].x * w, lm_list[16].y * h

        # compute speed (pixel displacement) from previous frame
        racket_speed = 0.0
        if wrist_x is not None and prev_wrist is not None:
            dx = wrist_x - prev_wrist[0]
            dy = wrist_y - prev_wrist[1]
            racket_speed = math.sqrt(dx * dx + dy * dy)
        if wrist_x is not None:
            prev_wrist = (wrist_x, wrist_y)
        else:
            # if no wrist detected, keep previous or zero
            prev_wrist = prev_wrist

        # Combine all features into a single vector for the frame
        frame_features = np.concatenate([pose_flat, left_hand_flat, right_hand_flat, np.array([racket_speed])], axis=0)
        seq_kps.append(frame_features)

    pose.close()
    hands.close()
    # Convert to numpy array (num_frames, feature_dim)
    if len(seq_kps) == 0:
        return np.zeros((0, 33 * 4 + 21 * 3 + 21 * 3 + 1))
    return np.vstack(seq_kps)

# -----------------------
# Sequence pad / truncate utilities
# -----------------------
def pad_or_truncate_sequence(seq_array, target_len=MAX_SEQ_LEN):
    """
    seq_array: numpy array (num_frames, feature_dim)
    If num_frames < target_len: pad with zeros (at the end).
    If num_frames > target_len: truncate by keeping last target_len frames (or first - choose one).
    We'll keep the last frames to capture immediate stroke.
    Returns array shape (target_len, feature_dim)
    """
    n, d = seq_array.shape
    if n >= target_len:
        return seq_array[-target_len:, :]
    else:
        pad = np.zeros((target_len - n, d))
        return np.vstack([seq_array, pad])

# -----------------------
# Dataset preparation pipeline
# -----------------------
def build_dataset_from_csv(labels_csv=LABELS_CSV, video_dir=VIDEO_DIR):
    """
    Read labels CSV, iterate videos and extract features per video.
    Returns:
      - X: numpy array (num_videos, MAX_SEQ_LEN, feature_dim)
      - y_spin: label array for spin (encoded int)
      - y_dir: label array for direction (encoded int)
      - encoders: dict of LabelEncoders for decoding predictions later
      - ids: list of video ids used
    This may take a while for many videos; consider caching features to disk (not implemented here).
    """
    df = pd.read_csv(labels_csv)
    video_ids = df['video_id'].tolist()
    spin_labels = df['spin_label'].tolist()
    dir_labels = df['direction_label'].tolist()

    # Label encoders
    spin_le = LabelEncoder()
    dir_le = LabelEncoder()
    y_spin_enc = spin_le.fit_transform(spin_labels)
    y_dir_enc = dir_le.fit_transform(dir_labels)

    features = []   # list of (MAX_SEQ_LEN, feature_dim)
    valid_ids = []
    valid_spin = []
    valid_dir = []

    for idx, vid in tqdm(enumerate(video_ids), total=len(video_ids), desc="Processing videos"):
        video_path = os.path.join(video_dir, f"{vid}.mp4")
        if not os.path.exists(video_path):
            # skip missing video
            print(f"Warning: missing video file {video_path}, skipping.")
            continue
        frames = sample_video_frames(video_path, target_fps=TARGET_FPS, max_frames=MAX_SEQ_LEN, img_size=IMG_SIZE)
        if len(frames) == 0:
            print(f"Warning: no frames extracted from {video_path}, skipping.")
            continue
        kp_seq = extract_keypoints_from_frames(frames)
        # handle the case where extraction returned zero rows
        if kp_seq.shape[0] == 0:
            print(f"Warning: no keypoints for {video_path}, skipping.")
            continue
        seq_padded = pad_or_truncate_sequence(kp_seq, target_len=MAX_SEQ_LEN)
        features.append(seq_padded)
        valid_ids.append(vid)
        valid_spin.append(y_spin_enc[idx])
        valid_dir.append(y_dir_enc[idx])

    X = np.stack(features, axis=0)
    y_spin = np.array(valid_spin)
    y_dir = np.array(valid_dir)
    encoders = {'spin': spin_le, 'direction': dir_le}
    return X, y_spin, y_dir, encoders, valid_ids

# -----------------------
# Model: TimeDistributed CNN + LSTM + Dense heads
# -----------------------
def build_cnn_lstm_model(input_shape, n_spin_classes, n_dir_classes, cnn_backbone='mobilenet'):
    """
    Build a model that:
      - applies a CNN backbone to each frame (TimeDistributed)
      - pools spatial features -> sequence of feature vectors
      - uses LSTM to model temporal dynamics
      - two heads: spin classification, direction classification
    input_shape: (MAX_SEQ_LEN, H, W, C)
    """
    seq_len, H, W, C = input_shape

    # We will use a small custom CNN or MobileNetV2 as backbone. For simplicity & speed, we'll use MobileNetV2.
    # Create a base MobileNetV2 for frame-level feature extraction (weights=None for portability; set 'imagenet' if available)
    base_cnn = MobileNetV2(input_shape=(H, W, C), include_top=False, weights=None)
    # Freeze or not? Weights=None so nothing to freeze. If you use imagenet weights, you may freeze some layers.

    # Build input
    frames_input = Input(shape=input_shape, name='frames_input')

    # TimeDistributed to apply CNN to each frame
    x = TimeDistributed(base_cnn)(frames_input)             # shape: (batch, seq, h', w', c')
    x = TimeDistributed(GlobalAveragePooling2D())(x)        # shape: (batch, seq, c')
    x = TimeDistributed(Dense(256, activation='relu'))(x)  # reduce dim per timestep
    x = TimeDistributed(Dropout(0.2))(x)

    # LSTM to capture temporal dynamics
    x = LSTM(128, return_sequences=False, name='lstm')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    # Two heads
    spin_out = Dense(64, activation='relu')(x)
    spin_out = Dropout(0.2)(spin_out)
    spin_out = Dense(n_spin_classes, activation='softmax', name='spin_output')(spin_out)

    dir_out = Dense(64, activation='relu')(x)
    dir_out = Dropout(0.2)(dir_out)
    dir_out = Dense(n_dir_classes, activation='softmax', name='dir_output')(dir_out)

    model = Model(inputs=frames_input, outputs=[spin_out, dir_out])
    model.compile(optimizer=Adam(learning_rate=1e-4),
                  loss={'spin_output': 'sparse_categorical_crossentropy', 'dir_output': 'sparse_categorical_crossentropy'},
                  metrics={'spin_output': 'accuracy', 'dir_output': 'accuracy'})
    return model

# -----------------------
# Data generator for Keras (to avoid storing RGB inputs for all frames in memory)
# -----------------------
class FeatureSequence(tf.keras.utils.Sequence):
    """
    Simple Keras Sequence that yields batches of frame-image arrays and labels.
    Expects X to be numpyarray shape (N, seq_len, feature_dim) ??? BUT our model expects images.
    NOTE: For this implementation, we use a hybrid approach:
          - We already extracted keypoint-based features in X_keypoints (num_samples, seq_len, feat_dim)
          - But our model as defined expects raw frames (seq_len, H, W, C) to feed through CNN backbone.
    To accommodate both approaches:
      Option A (preferred for simplicity): create a simpler model that consumes keypoint feature sequences
      Option B: extract and store frame-image sequences (large memory) and use the CNN-LSTM as above.
    We'll implement both options below and use keypoint-only LSTM by default for memory/speed reasons.
    """

    def __init__(self, X_frames=None, X_keypoints=None, y_spin=None, y_dir=None, batch_size=BATCH_SIZE, shuffle=True):
        """
        Provide either:
          - X_frames: numpy array (N, seq_len, H, W, C)  [heavy]
          - X_keypoints: numpy array (N, seq_len, feat_dim) [efficient]
        y_spin, y_dir: integer arrays
        """
        assert (X_frames is not None) or (X_keypoints is not None), "Provide frame arrays or keypoint arrays"
        self.X_frames = X_frames
        self.X_keypoints = X_keypoints
        self.y_spin = y_spin
        self.y_dir = y_dir
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(self.y_spin))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.y_spin) / self.batch_size))

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size: (idx + 1) * self.batch_size]
        if self.X_frames is not None:
            batch_X = self.X_frames[batch_idx].astype('float32') / 255.0
        else:
            # For keypoint model, we may expand dims to be consumed by LSTM
            batch_X = self.X_keypoints[batch_idx].astype('float32')
        batch_y_spin = self.y_spin[batch_idx]
        batch_y_dir = self.y_dir[batch_idx]
        if self.X_frames is not None:
            return batch_X, {'spin_output': batch_y_spin, 'dir_output': batch_y_dir}
        else:
            return batch_X, {'spin_output': batch_y_spin, 'dir_output': batch_y_dir}

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

# -----------------------
# Alternative: Keypoint-only LSTM model
# -----------------------
def build_keypoint_lstm_model(input_shape, n_spin_classes, n_dir_classes):
    """
    When using features extracted by Mediapipe (keypoints + racket speed), it's much lighter to use:
      Input -> LSTM -> Dense heads
    input_shape: (seq_len, feat_dim)
    """
    inp = Input(shape=input_shape, name='kp_seq')
    x = LSTM(128, return_sequences=True)(inp)
    x = LSTM(64, return_sequences=False)(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    spin = Dense(64, activation='relu')(x)
    spin = Dropout(0.2)(spin)
    spin = Dense(n_spin_classes, activation='softmax', name='spin_output')(spin)

    direction = Dense(64, activation='relu')(x)
    direction = Dropout(0.2)(direction)
    direction = Dense(n_dir_classes, activation='softmax', name='dir_output')(direction)

    model = Model(inputs=inp, outputs=[spin, direction])
    model.compile(optimizer=Adam(1e-4),
                  loss={'spin_output': 'sparse_categorical_crossentropy', 'dir_output': 'sparse_categorical_crossentropy'},
                  metrics={'spin_output': 'accuracy', 'dir_output': 'accuracy'})
    return model

# -----------------------
# Training & evaluation orchestration
# -----------------------
def train_keypoint_model(X, y_spin, y_dir, encoders, epochs=EPOCHS, batch_size=BATCH_SIZE, save_path=MODEL_SAVE_PATH):
    """
    Train the lightweight keypoint LSTM model on extracted features.
    X shape: (N, seq_len, feat_dim)
    y_* shape: (N,)
    """
    n_samples, seq_len, feat_dim = X.shape
    n_spin = len(np.unique(y_spin))
    n_dir = len(np.unique(y_dir))

    # Split into train / val / test
    X_train, X_tmp, yspin_train, yspin_tmp, ydir_train, ydir_tmp = train_test_split(
        X, y_spin, y_dir, test_size=0.3, random_state=RANDOM_SEED, stratify=y_spin
    )
    X_val, X_test, yspin_val, yspin_test, ydir_val, ydir_test = train_test_split(
        X_tmp, yspin_tmp, ydir_tmp, test_size=0.5, random_state=RANDOM_SEED, stratify=yspin_tmp
    )

    model = build_keypoint_lstm_model((seq_len, feat_dim), n_spin, n_dir)
    model.summary()

    # Callbacks
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    ckpt = ModelCheckpoint(save_path, save_best_only=True, monitor='val_loss', verbose=1)
    es = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1)
    rlr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, verbose=1)

    # Data sequences
    train_seq = FeatureSequence(X_keypoints=X_train, y_spin=yspin_train, y_dir=ydir_train, batch_size=batch_size, shuffle=True)
    val_seq = FeatureSequence(X_keypoints=X_val, y_spin=yspin_val, y_dir=ydir_val, batch_size=batch_size, shuffle=False)

    history = model.fit(train_seq,
                        validation_data=val_seq,
                        epochs=epochs,
                        callbacks=[ckpt, es, rlr],
                        workers=4,
                        use_multiprocessing=False)

    # Evaluate on test set
    test_seq = FeatureSequence(X_keypoints=X_test, y_spin=yspin_test, y_dir=ydir_test, batch_size=batch_size, shuffle=False)
    eval_res = model.evaluate(test_seq)
    print("Test evaluation:", eval_res)

    # Detailed classification reports
    preds = model.predict(test_seq)
    spin_probs, dir_probs = preds  # each shape (num_test, classes)
    yspin_pred = np.argmax(spin_probs, axis=1)
    ydir_pred = np.argmax(dir_probs, axis=1)

    print("Spin classification report:")
    print(classification_report(yspin_test, yspin_pred, target_names=encoders['spin'].classes_))
    print("Direction classification report:")
    print(classification_report(ydir_test, ydir_pred, target_names=encoders['direction'].classes_))

    return model, history

# -----------------------
# Inference utility
# -----------------------
def predict_video_spin_direction(model, video_path, encoders, sample_fps=TARGET_FPS):
    """
    Given a trained model and a video path, extract frames, compute keypoint features,
    pad/truncate sequence, and predict spin & direction (returns labels + probabilities).
    """
    frames = sample_video_frames(video_path, target_fps=sample_fps, max_frames=MAX_SEQ_LEN, img_size=IMG_SIZE)
    if len(frames) == 0:
        raise ValueError("No frames extracted")
    kp_seq = extract_keypoints_from_frames(frames)
    seq = pad_or_truncate_sequence(kp_seq, target_len=MAX_SEQ_LEN)
    X = np.expand_dims(seq.astype('float32'), axis=0)  # shape (1, seq_len, feat_dim)
    spin_prob, dir_prob = model.predict(X)
    spin_idx = np.argmax(spin_prob, axis=1)[0]
    dir_idx = np.argmax(dir_prob, axis=1)[0]
    spin_label = encoders['spin'].inverse_transform([spin_idx])[0]
    dir_label = encoders['direction'].inverse_transform([dir_idx])[0]
    return {
        'spin_label': spin_label,
        'spin_probs': spin_prob[0],
        'direction_label': dir_label,
        'direction_probs': dir_prob[0]
    }

# -----------------------
# Main entrypoint
# -----------------------
def main():
    # 1) Build dataset (extract or load cached features)
    # Note: For larger datasets you should cache extracted features (e.g., np.save) to avoid repeating Mediapipe runs.
    print("Building dataset from CSV and videos...")
    X, y_spin, y_dir, encoders, ids = build_dataset_from_csv(LABELS_CSV, VIDEO_DIR)
    print("Dataset shapes:", X.shape, y_spin.shape, y_dir.shape)
    # If dataset small, you may want to augment by time-warping, flipping (left/right), jittering keypoints etc.

    # 2) Normalize features per-dimension (simple standardization across dataset)
    nsamples, seq_len, feat_dim = X.shape
    X_flat = X.reshape(-1, feat_dim)
    mean = X_flat.mean(axis=0)
    std = X_flat.std(axis=0) + 1e-8
    X = (X - mean) / std

    # 3) Train keypoint-only LSTM model (fast & memory-light)
    print("Training keypoint-only LSTM model...")
    model, history = train_keypoint_model(X, y_spin, y_dir, encoders, epochs=EPOCHS, batch_size=BATCH_SIZE, save_path=MODEL_SAVE_PATH)

    # 4) Example inference on a sample video (first id)
    if len(ids) > 0:
        sample_vid = os.path.join(VIDEO_DIR, f"{ids[0]}.mp4")
        print("Running inference on sample video:", sample_vid)
        pred = predict_video_spin_direction(model, sample_vid, encoders)
        print("Prediction:", pred)

    print("All done. Model saved to:", MODEL_SAVE_PATH)

if __name__ == "__main__":
    main()
