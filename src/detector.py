from collections import Counter, defaultdict

import cv2
import numpy as np
from ultralytics import YOLO


class FishDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.names = self.model.names

    def detect(
        self,
        image,
        conf=0.25,
        imgsz=960,
        iou=0.75,
        use_slicing=False,
        augment=False,
        classes=None,
        min_area_ratio=0.0001,
        max_area_ratio=0.35,
    ):
        if use_slicing:
            return self._detect_sliced(
                image,
                conf=conf,
                imgsz=imgsz,
                iou=iou,
                augment=augment,
                classes=classes,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
            )

        results = self.model.predict(
            source=image,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=1000,
            augment=augment,
            classes=classes,
            verbose=False
        )

        result = results[0]
        detections = self._boxes_to_detections(result.boxes)
        detections = self._filter_detections(
            detections,
            image.shape,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
        )
        detections = self.stabilize_detections(detections)
        result_image = self._draw_detections(image, detections)

        return result_image, detections

    def detect_ensemble(
        self,
        images,
        display_image=None,
        conf=0.25,
        imgsz=960,
        iou=0.75,
        augment=False,
        classes=None,
        min_area_ratio=0.0001,
        max_area_ratio=0.35,
    ):
        boxes = []
        scores = []
        class_ids = []

        for image in images:
            self._append_predictions(
                image,
                boxes,
                scores,
                class_ids,
                x_offset=0,
                y_offset=0,
                conf=conf,
                imgsz=imgsz,
                iou=iou,
                augment=augment,
                classes=classes,
            )

        keep = self._nms_by_class(boxes, scores, class_ids, conf=conf, iou=iou)
        detections = []

        for idx in keep:
            cls_id = class_ids[idx]
            detections.append({
                "class_id": cls_id,
                "class_name": self._class_name(cls_id),
                "confidence": scores[idx],
                "bbox": boxes[idx]
            })

        base_image = display_image if display_image is not None else images[0]
        detections = self._filter_detections(
            detections,
            base_image.shape,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
        )
        detections = self.stabilize_detections(detections)
        result_image = self._draw_detections(base_image, detections)
        return result_image, detections

    def detect_recall_boost(
        self,
        images,
        display_image=None,
        conf=0.25,
        secondary_conf=0.03,
        imgsz=1280,
        iou=0.75,
        augment=True,
        classes=None,
        min_area_ratio=0.0001,
        max_area_ratio=0.50,
        duplicate_iou=0.65,
        max_extra=16,
    ):
        base_image = display_image if display_image is not None else images[0]
        _, detections = self.detect_ensemble(
            images,
            display_image=base_image,
            conf=conf,
            imgsz=imgsz,
            iou=iou,
            augment=False,
            classes=classes,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
        )
        for item in detections:
            item["source"] = "主检"

        boxes = []
        scores = []
        class_ids = []

        for image in images:
            for size in (640, 960, 1280, 1536):
                self._append_predictions(
                    image,
                    boxes,
                    scores,
                    class_ids,
                    x_offset=0,
                    y_offset=0,
                    conf=secondary_conf,
                    imgsz=size,
                    iou=0.90,
                    augment=augment,
                    classes=classes,
                )

        extra = []
        candidates = sorted(
            zip(boxes, scores, class_ids),
            key=lambda item: item[1],
            reverse=True,
        )

        for box, score, cls_id in candidates:
            candidate = {
                "class_id": cls_id,
                "class_name": self._class_name(cls_id),
                "confidence": score,
                "bbox": box,
                "source": "补检",
            }

            if not self._filter_detections(
                [candidate],
                base_image.shape,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
            ):
                continue

            if self._merge_or_add_candidate(candidate, detections, extra, duplicate_iou):
                if len(extra) >= max_extra:
                    break

        if len(extra) < max_extra:
            for image in images:
                for tile_size in (320, 256):
                    _, sliced_detections = self._detect_sliced(
                        image,
                        conf=max(0.10, secondary_conf),
                        imgsz=640,
                        iou=0.55,
                        tile_size=tile_size,
                        overlap=0.35,
                        augment=augment,
                        classes=classes,
                        min_area_ratio=min_area_ratio,
                        max_area_ratio=max_area_ratio,
                    )

                    for candidate in sliced_detections:
                        candidate = dict(candidate)
                        candidate["source"] = "切片"
                        if self._merge_or_add_candidate(candidate, detections, extra, duplicate_iou):
                            if len(extra) >= max_extra:
                                break
                    if len(extra) >= max_extra:
                        break
                if len(extra) >= max_extra:
                    break

        detections = sorted(detections + extra, key=lambda item: item["confidence"], reverse=True)
        detections = self.stabilize_detections(detections)
        result_image = self._draw_detections(base_image, detections)
        return result_image, detections

    def _detect_sliced(
        self,
        image,
        conf=0.30,
        imgsz=960,
        iou=0.45,
        tile_size=768,
        overlap=0.25,
        augment=False,
        classes=None,
        min_area_ratio=0.0001,
        max_area_ratio=0.35,
    ):
        h, w = image.shape[:2]
        boxes = []
        scores = []
        class_ids = []

        # Run one full-frame pass first so slicing improves small targets
        # without sacrificing large or partially cropped targets.
        self._append_predictions(
            image,
            boxes,
            scores,
            class_ids,
            x_offset=0,
            y_offset=0,
            conf=conf,
            imgsz=imgsz,
            iou=iou,
            augment=augment,
            classes=classes,
        )

        for x1, y1, x2, y2 in self._iter_windows(w, h, tile_size, overlap):
            crop = image[y1:y2, x1:x2]
            self._append_predictions(
                crop,
                boxes,
                scores,
                class_ids,
                x_offset=x1,
                y_offset=y1,
                conf=conf,
                imgsz=imgsz,
                iou=iou,
                augment=augment,
                classes=classes,
            )

        keep = self._nms_by_class(boxes, scores, class_ids, conf=conf, iou=iou)
        detections = []

        for idx in keep:
            cls_id = class_ids[idx]
            detections.append({
                "class_id": cls_id,
                "class_name": self._class_name(cls_id),
                "confidence": scores[idx],
                "bbox": boxes[idx]
            })

        detections = self._filter_detections(
            detections,
            image.shape,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
        )
        detections = self.stabilize_detections(detections)
        result_image = self._draw_detections(image, detections)
        return result_image, detections

    def stabilize_detections(self, detections):
        if not detections:
            return []

        retained = []
        for item in detections:
            confidence = float(item.get("confidence", 0.0))
            if confidence < 0.25 and not self._is_border_partial_candidate(item):
                continue

            updated = dict(item)
            if confidence < 0.25:
                updated["confidence_level"] = "very_low"
            elif confidence < 0.45:
                updated["confidence_level"] = "low"
            else:
                updated["confidence_level"] = "normal"
            retained.append(updated)

        retained = self._filter_low_quality_false_positives(retained)
        if not retained:
            return []

        retained = self.cross_iou_filter(retained, iou_threshold=0.50)

        class_counts = Counter()
        confidence_sums = defaultdict(float)
        best_by_class = {}

        for item in retained:
            class_key = item.get("class_id", item.get("class_name"))
            class_counts[class_key] += 1
            confidence = float(item.get("confidence", 0.0))
            confidence_sums[class_key] += confidence

            current_best = best_by_class.get(class_key)
            if current_best is None or confidence > float(current_best.get("confidence", 0.0)):
                best_by_class[class_key] = item

        dominant_key = max(
            class_counts,
            key=lambda key: (
                class_counts[key],
                confidence_sums[key],
                float(best_by_class[key].get("confidence", 0.0)),
            ),
        )
        dominant_item = best_by_class[dominant_key]
        dominant_class_id = dominant_item.get("class_id")
        dominant_class_name = dominant_item.get("class_name")
        if dominant_class_name is None:
            dominant_class_name = self._class_name(dominant_class_id)
        dominant_ratio = class_counts[dominant_key] / len(retained)

        allow_class_stabilization = len(retained) >= 3 and dominant_ratio > 0.60
        non_dominant_keys = {
            item.get("class_id", item.get("class_name"))
            for item in retained
            if item.get("class_id", item.get("class_name")) != dominant_key
        }
        keep_diversity_item_id = None
        if non_dominant_keys:
            non_dominant_items = [
                item
                for item in retained
                if item.get("class_id", item.get("class_name")) != dominant_key
            ]
            high_conf_non_dominant = [
                item
                for item in non_dominant_items
                if float(item.get("confidence", 0.0)) >= 0.40
            ]
            if not high_conf_non_dominant:
                keep_diversity_item_id = id(
                    max(non_dominant_items, key=lambda item: float(item.get("confidence", 0.0)))
                )

        for item in retained:
            item["dominant_class_ratio"] = dominant_ratio

            if not allow_class_stabilization:
                continue

            item_class = item.get("class_id", item.get("class_name"))
            if item_class == dominant_key:
                continue
            if id(item) == keep_diversity_item_id:
                continue

            if float(item.get("confidence", 0.0)) < 0.40:
                if dominant_class_id is not None:
                    item["class_id"] = dominant_class_id
                item["class_name"] = dominant_class_name
                item["class_stabilized"] = True

        return retained

    @staticmethod
    def _filter_low_quality_false_positives(detections):
        filtered = []
        fallback_width = max([float(item["bbox"][2]) for item in detections] or [1.0])
        fallback_height = max([float(item["bbox"][3]) for item in detections] or [1.0])

        for item in detections:
            confidence = float(item.get("confidence", 0.0))
            x1, y1, x2, y2 = item["bbox"]
            width = max(1.0, float(item.get("image_width", 0.0)) or fallback_width)
            height = max(1.0, float(item.get("image_height", 0.0)) or fallback_height)

            box_w = max(0.0, x2 - x1)
            box_h = max(0.0, y2 - y1)
            area_ratio = (box_w * box_h) / (width * height)
            center_y = ((y1 + y2) / 2.0) / height
            touches_bottom = y2 >= height * 0.94
            touches_side = x1 <= width * 0.02 or x2 >= width * 0.98
            from_recall_boost = item.get("source") == "补检"

            likely_bottom_background = (
                confidence < 0.30
                and area_ratio > 0.12
                and center_y > 0.68
                and (touches_bottom or touches_side or from_recall_boost)
            )
            likely_large_recall_noise = (
                from_recall_boost
                and confidence < 0.35
                and area_ratio > 0.16
                and center_y > 0.62
            )

            if likely_bottom_background or likely_large_recall_noise:
                continue

            filtered.append(item)

        return filtered

    @staticmethod
    def _is_border_partial_candidate(item):
        confidence = float(item.get("confidence", 0.0))
        if confidence < 0.18:
            return False
        if item.get("source") not in {"补检", "切片"}:
            return False

        x1, y1, x2, y2 = item["bbox"]
        width = max(1.0, float(item.get("image_width", 0.0)) or float(x2) or 1.0)
        height = max(1.0, float(item.get("image_height", 0.0)) or float(y2) or 1.0)

        box_w = max(0.0, x2 - x1)
        box_h = max(0.0, y2 - y1)
        area_ratio = (box_w * box_h) / (width * height)
        height_ratio = box_h / height
        touches_side = x1 <= width * 0.02 or x2 >= width * 0.98

        return touches_side and 0.006 <= area_ratio <= 0.045 and height_ratio >= 0.10

    def cross_iou_filter(self, detections, iou_threshold=0.50):
        if len(detections) < 2:
            return detections

        ordered = sorted(detections, key=lambda item: float(item.get("confidence", 0.0)), reverse=True)
        removed = set()

        for i, current in enumerate(ordered):
            if i in removed:
                continue

            for j in range(i + 1, len(ordered)):
                if j in removed:
                    continue

                if self._is_same_target(current["bbox"], ordered[j]["bbox"], iou_threshold=iou_threshold):
                    removed.add(j)

        return [item for index, item in enumerate(ordered) if index not in removed]

    def _merge_or_add_candidate(self, candidate, detections, extra, duplicate_iou):
        duplicate_collection = None
        duplicate_index = None
        duplicate_confidence = -1.0

        for collection in (detections, extra):
            for idx, item in enumerate(collection):
                iou = self._box_iou(candidate["bbox"], item["bbox"])
                if iou >= duplicate_iou or self._is_same_target(
                    candidate["bbox"],
                    item["bbox"],
                    iou_threshold=min(0.50, duplicate_iou),
                ):
                    item_confidence = float(item.get("confidence", 0.0))
                    if item_confidence > duplicate_confidence:
                        duplicate_collection = collection
                        duplicate_index = idx
                        duplicate_confidence = item_confidence

        if duplicate_collection is not None:
            if float(candidate.get("confidence", 0.0)) > duplicate_confidence:
                existing = duplicate_collection[duplicate_index]
                candidate_area = self._box_area(candidate["bbox"])
                existing_area = self._box_area(existing["bbox"])
                candidate_is_not_fragment = candidate_area >= existing_area * 0.65
                existing_is_weak = duplicate_confidence < 0.50

                if candidate_is_not_fragment or existing_is_weak:
                    duplicate_collection[duplicate_index] = candidate
            return False

        extra.append(candidate)
        return True

    def _is_same_target(self, box_a, box_b, iou_threshold=0.50):
        iou, overlap_min, center_distance = self._box_overlap_metrics(box_a, box_b)
        return (
            iou > iou_threshold
            or overlap_min > 0.78
            or (overlap_min > 0.50 and center_distance < 0.55)
        )

    @staticmethod
    def _box_area(box):
        x1, y1, x2, y2 = box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @staticmethod
    def _box_overlap_metrics(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        iou = inter_area / (area_a + area_b - inter_area + 1e-9)
        overlap_min = inter_area / (min(area_a, area_b) + 1e-9)

        acx = (ax1 + ax2) / 2.0
        acy = (ay1 + ay2) / 2.0
        bcx = (bx1 + bx2) / 2.0
        bcy = (by1 + by2) / 2.0
        min_w = max(1.0, min(ax2 - ax1, bx2 - bx1))
        min_h = max(1.0, min(ay2 - ay1, by2 - by1))
        center_distance = (((acx - bcx) / min_w) ** 2 + ((acy - bcy) / min_h) ** 2) ** 0.5

        return iou, overlap_min, center_distance

    def _append_predictions(
        self,
        source,
        boxes,
        scores,
        class_ids,
        x_offset,
        y_offset,
        conf,
        imgsz,
        iou,
        augment,
        classes,
    ):
        results = self.model.predict(
            source=source,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=1000,
            augment=augment,
            classes=classes,
            verbose=False,
        )

        result = results[0]
        if result.boxes is None:
            return

        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf_value = float(box.conf[0])
            bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy().tolist()
            boxes.append([bx1 + x_offset, by1 + y_offset, bx2 + x_offset, by2 + y_offset])
            scores.append(conf_value)
            class_ids.append(cls_id)

    def _boxes_to_detections(self, boxes):
        detections = []

        if boxes is None:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0])
            conf_value = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy().tolist()

            detections.append({
                "class_id": cls_id,
                "class_name": self._class_name(cls_id),
                "confidence": conf_value,
                "bbox": xyxy
            })

        return detections

    @staticmethod
    def _filter_detections(detections, image_shape, min_area_ratio, max_area_ratio):
        h, w = image_shape[:2]
        image_area = float(w * h)
        filtered = []

        for item in detections:
            x1, y1, x2, y2 = item["bbox"]
            box_w = max(0.0, x2 - x1)
            box_h = max(0.0, y2 - y1)
            area_ratio = (box_w * box_h) / image_area

            if area_ratio < min_area_ratio:
                continue
            if area_ratio > max_area_ratio:
                continue

            item["image_width"] = w
            item["image_height"] = h
            touches_border = x1 <= 1 or y1 <= 1 or x2 >= w - 1 or y2 >= h - 1
            if (
                touches_border
                and item["confidence"] < 0.40
                and not FishDetector._is_border_partial_candidate(item)
            ):
                continue

            filtered.append(item)

        return filtered

    @staticmethod
    def _box_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

        return inter_area / (area_a + area_b - inter_area + 1e-9)

    @staticmethod
    def _iter_windows(width, height, tile_size, overlap):
        tile_w = min(tile_size, width)
        tile_h = min(tile_size, height)
        stride_x = max(1, int(tile_w * (1.0 - overlap)))
        stride_y = max(1, int(tile_h * (1.0 - overlap)))

        xs = list(range(0, max(width - tile_w, 0) + 1, stride_x))
        ys = list(range(0, max(height - tile_h, 0) + 1, stride_y))

        if xs[-1] != width - tile_w:
            xs.append(width - tile_w)
        if ys[-1] != height - tile_h:
            ys.append(height - tile_h)

        for y in ys:
            for x in xs:
                yield x, y, x + tile_w, y + tile_h

    @staticmethod
    def _nms_by_class(boxes, scores, class_ids, conf, iou):
        if not boxes:
            return []

        keep = []
        for cls_id in sorted(set(class_ids)):
            indices = [i for i, item in enumerate(class_ids) if item == cls_id]
            xywh = []
            cls_scores = []

            for i in indices:
                x1, y1, x2, y2 = boxes[i]
                xywh.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
                cls_scores.append(float(scores[i]))

            selected = cv2.dnn.NMSBoxes(xywh, cls_scores, conf, iou)
            if len(selected) == 0:
                continue

            for selected_idx in np.array(selected).reshape(-1):
                keep.append(indices[int(selected_idx)])

        keep.sort(key=lambda i: scores[i], reverse=True)
        return keep

    def _draw_detections(self, image, detections):
        result = image.copy()

        for item in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in item["bbox"]]
            cls_id = item["class_id"]
            color = self._color_for_class(cls_id)
            label = f'{item["class_name"]} {item["confidence"]:.2f}'

            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y1 = max(0, y1 - text_size[1] - baseline - 4)
            label_y2 = y1
            cv2.rectangle(result, (x1, label_y1), (x1 + text_size[0] + 6, label_y2), color, -1)
            cv2.putText(
                result,
                label,
                (x1 + 3, max(text_size[1] + 2, y1 - baseline - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        return result

    def _class_name(self, cls_id):
        if isinstance(self.names, dict):
            return self.names.get(cls_id, str(cls_id))
        if 0 <= cls_id < len(self.names):
            return self.names[cls_id]
        return str(cls_id)

    @staticmethod
    def _color_for_class(cls_id):
        palette = [
            (56, 189, 248),
            (34, 197, 94),
            (248, 113, 113),
            (250, 204, 21),
            (168, 85, 247),
            (251, 146, 60),
        ]
        return palette[cls_id % len(palette)]
