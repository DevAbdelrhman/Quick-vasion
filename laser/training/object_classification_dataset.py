"""OpenPVSG object crops generated from the repository's panoptic masks."""
import os
import random
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from laser.evaluation.openpvsg_base_dataset import OpenPVSGBaseDataset
from laser.models.object_classifier import MEAN, STD
from laser.utils import get_start_end


class OpenPVSGObjectCropDataset(Dataset):
    def __init__(self, dataset_dir, annotation_file="pvsg.json", phase="train",
                 image_size=224, min_object_area=32, data_percentage=100, seed=42):
        random.seed(seed)
        self.base = OpenPVSGBaseDataset(
            dataset_dir, annotation_file, device="cpu", data_percentage=data_percentage,
            cache_path=None, phase=phase, require_gpt_spec=False,
        )
        self.classes = list(self.base.CLASSES)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.samples = []
        self.frame_cache = OrderedDict()
        self.cache_limit = 24

        for dp in self.base.dataset:
            source = dp["dataset"]
            video_id = dp["data_id"]
            ext = "MP4" if source == "epic_kitchen" else "mp4"
            video_path = os.path.join(self.base.video_dirs[source], f"{video_id}.{ext}")
            mask_dir = os.path.join(self.base.mask_dirs[source], video_id)
            if not os.path.isfile(video_path) or not os.path.isdir(mask_dir):
                continue
            names = [n for n in os.listdir(mask_dir) if n.lower().endswith(".png")]
            names.sort(key=lambda n: (0, int(Path(n).stem)) if Path(n).stem.isdigit()
                       else (1, Path(n).stem))
            start, end = get_start_end(dp["caption"])
            start, end = max(0, int(start)), min(int(end), len(names))
            for frame_idx in range(start, end):
                mask_path = os.path.join(mask_dir, names[frame_idx])
                try:
                    pan = np.asarray(Image.open(mask_path))
                    if pan.ndim == 3:
                        pan = pan[..., 0]
                except (OSError, ValueError):
                    continue
                for instance in np.unique(pan):
                    instance = int(instance)
                    if instance == 0 or instance > len(dp["objects"]):
                        continue
                    category = dp["objects"][instance - 1].get("category")
                    if category not in self.class_to_idx:
                        continue
                    if int(np.count_nonzero(pan == instance)) < min_object_area:
                        continue
                    self.samples.append((video_path, mask_path, frame_idx, instance,
                                         self.class_to_idx[category]))

        # Remove duplicates caused by overlapping caption windows.
        unique = {(s[0], s[2], s[3]): s for s in self.samples}
        self.samples = list(unique.values())
        if phase == "train":
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(8),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
                transforms.ToTensor(), transforms.Normalize(MEAN, STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(), transforms.Normalize(MEAN, STD),
            ])
        if not self.samples:
            raise RuntimeError(f"No object crops found for OpenPVSG phase={phase}. Check data paths.")

    def __len__(self):
        return len(self.samples)

    def _frame(self, path, index):
        key = (path, index)
        if key in self.frame_cache:
            self.frame_cache.move_to_end(key)
            return self.frame_cache[key]
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Cannot read frame {index} from {path}")
        self.frame_cache[key] = frame
        if len(self.frame_cache) > self.cache_limit:
            self.frame_cache.popitem(last=False)
        return frame

    @staticmethod
    def _crop(frame, pan, instance):
        h, w = frame.shape[:2]
        if pan.shape != (h, w):
            pan = cv2.resize(pan.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
        mask = pan == instance
        ys, xs = np.where(mask)
        if not xs.size:
            raise RuntimeError(f"Empty mask for instance {instance}")
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        side = max(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        x1, y1 = max(0, cx - side // 2), max(0, cy - side // 2)
        x2, y2 = min(w, x1 + side), min(h, y1 + side)
        isolated = np.full_like(frame, 255)
        isolated[mask] = frame[mask]
        crop = isolated[y1:y2, x1:x2]
        if crop.size == 0:
            raise RuntimeError(f"Invalid crop for instance {instance}")
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    def __getitem__(self, index):
        video, mask_path, frame_idx, instance, label = self.samples[index]
        frame = self._frame(video, frame_idx)
        pan = np.asarray(Image.open(mask_path))
        if pan.ndim == 3:
            pan = pan[..., 0]
        return self.transform(self._crop(frame, pan, instance)), label
