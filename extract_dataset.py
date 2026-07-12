import os
import sys
import io
import numpy as np
from R3MEncoder import R3MEncoder
import tensorflow as tf
import tensorflow_datasets as tfds
from tqdm import tqdm

GCS_BUCKET = "gs://full_dataset_encoding"

DATASET_SIZE = 10000

def _get_label(episode):
    """True = success, False = failure, None = unknown."""
    try:
        steps = list(episode["steps"])
        reward = float(steps[-1]["reward"].numpy())
        if reward == 1.0:
            return 1
        if reward == 0.0:
            return 0
    except (KeyError, Exception):
        pass
    return None

def extract_dataset(dataset="droid", out_dir="./data"):
    # os.makedirs(out_dir, exist_ok=True)
    ds = tfds.load(dataset, data_dir="gs://gresearch/robotics", split="train", shuffle_files=True)
    encoder = R3MEncoder()
    print("\033[92mloaded encoder ...\033[0m")

    num_success = 0
    num_fail = 0
    episode_bar = tqdm(total=DATASET_SIZE, desc="episodes")
    i = 0
    for index, episode in enumerate(ds):
        # process labell
        label = _get_label(episode)
        if label is None or (label == 1 and num_success > num_fail) or (label == 0 and num_fail > DATASET_SIZE / 2):
            continue
        if label == 1:
            num_success += 1
        else:
            num_fail += 1

        # proccess dataset
        steps = list(episode["steps"])
        metadata = {}
        metadata["file_path"] = episode["episode_metadata"]["file_path"]
        metadata["language_intruction"] = steps[0]["language_instruction"]

        x_list = []
        y = label
        for step in tqdm(steps, desc=f"ep {i} steps", leave=False):
            observation = step["observation"]
            action  = step["action_dict"]
            kinematics = np.concatenate([
                observation["gripper_position"].numpy(),
                observation["cartesian_position"].numpy(),
                observation["joint_position"].numpy(),
                action["gripper_position"].numpy(),
                action["gripper_velocity"].numpy(),
                action["cartesian_position"].numpy(),
                action["cartesian_velocity"].numpy(),
                action["joint_position"].numpy(),
                action["joint_velocity"].numpy()
            ])

            # embed wrist image via r3m
            wrist_image = observation["wrist_image_left"]
            wrist_image_embedding = encoder.encode_image(wrist_image)

            x_list.append(np.concatenate([kinematics, wrist_image_embedding]))

        x = np.array(x_list, dtype=np.float32)

        # save episode to output dir
        # np.savez(
        #     f"{out_dir}/ep_{i:06d}.npz",
        #     y=y,
        #     x=x,
        #     file_path=np.array(str(metadata["file_path"])),
        #     language_instruction=np.array(str(metadata["language_intruction"])),
        # )

        # save episode to GCS
        buf = io.BytesIO()
        np.savez(buf, y=y, x=x,
                 file_path=np.array(str(metadata["file_path"])),
                 language_instruction=np.array(str(metadata["language_intruction"])))
        buf.seek(0)
        gcs_path = f"{GCS_BUCKET}/data/ep_{i:06d}.npz"
        with tf.io.gfile.GFile(gcs_path, "wb") as f:
            f.write(buf.read())

        episode_bar.update(1)
        episode_bar.set_postfix(success=num_success, fail=num_fail)

        # done collecting data
        if num_success + num_fail == DATASET_SIZE:
            print(f"\033[33m{index - i} episodes skipped during extraction ...\033[0m")
            break

        i += 1

if __name__ == "__main__":
    extract_dataset()


