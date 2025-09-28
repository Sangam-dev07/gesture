from typing import List, Dict, Optional
import math


FINGER_TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
FINGER_IPS = {"thumb": 3, "index": 6, "middle": 10, "ring": 14, "pinky": 18}


class GestureRecognizer:
    def __init__(self) -> None:
        pass

    def fingers_up(self, hand: Dict) -> Dict[str, bool]:
        lm = hand["landmarks"]
        handedness = (hand.get("handedness") or "Right").lower()
        fingers = {}

        # Non-thumb fingers: tip y < pip y when finger is up (image origin top-left)
        for name in ["index", "middle", "ring", "pinky"]:
            tip = lm[FINGER_TIPS[name]]
            pip = lm[FINGER_IPS[name]]
            fingers[name] = tip[1] < pip[1]

        # Thumb: use x-axis; orientation depends on handedness
        thumb_tip = lm[FINGER_TIPS["thumb"]]
        thumb_ip = lm[FINGER_IPS["thumb"]]
        if handedness == "right":
            fingers["thumb"] = thumb_tip[0] < thumb_ip[0]
        else:
            fingers["thumb"] = thumb_tip[0] > thumb_ip[0]

        return fingers

    def recognize(self, hands: List[Dict]) -> Optional[str]:
        if not hands:
            return None

        # Evaluate the first hand by default
        f = self.fingers_up(hands[0])
        lm = hands[0]["landmarks"]

        # Helpers for size and proximity
        def bbox_size(points):
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            return math.hypot(max(xs) - min(xs), max(ys) - min(ys))

        def is_touching(i, j, ratio=0.18):
            size = bbox_size(lm) or 1e-6
            dx = lm[i][0] - lm[j][0]
            dy = lm[i][1] - lm[j][1]
            return math.hypot(dx, dy) < ratio * size

        # Basic mappings
        # OK sign: thumb tip touches index tip, others generally up
        if is_touching(FINGER_TIPS["thumb"], FINGER_TIPS["index"]) and f["middle"] and f["ring"]:
            return "OK"

        # ---- ASL Alphabet (heuristic approximations) ----
        # A: all fingers down (fist). Map to ASL_A.
        if not f["thumb"] and not f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
            return "ASL_A"

        # B: four fingers up, thumb down across palm.
        if not f["thumb"] and f["index"] and f["middle"] and f["ring"] and f["pinky"]:
            return "ASL_B"

        # D: index up only (others down). Approximation.
        if f["index"] and not f["thumb"] and not f["middle"] and not f["ring"] and not f["pinky"]:
            return "ASL_D"

        # I: pinky up only.
        if f["pinky"] and not f["thumb"] and not f["index"] and not f["middle"] and not f["ring"]:
            return "ASL_I"

        # L: thumb + index up; others down (already supported)
        if f["thumb"] and f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
            return "ASL_L"

        # V: index + middle up; ring + pinky down (peace)
        if f["index"] and f["middle"] and not f["ring"] and not f["pinky"]:
            return "ASL_V"

        # W: index + middle + ring up; pinky down; thumb any
        if f["index"] and f["middle"] and f["ring"] and not f["pinky"]:
            return "ASL_W"

        # Y: thumb + pinky up; others down (already supported)
        if f["thumb"] and not f["index"] and not f["middle"] and not f["ring"] and f["pinky"]:
            return "ASL_Y"

        # ASL Y / Call Me: thumb and pinky up, others down
        if f["thumb"] and not f["index"] and not f["middle"] and not f["ring"] and f["pinky"]:
            return "ASL_Y"

        # ROCK (horns): index and pinky up; middle and ring down
        if not f["middle"] and not f["ring"] and f["index"] and f["pinky"]:
            return "ROCK"

        # ASL L: thumb and index up; others down
        if f["thumb"] and f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
            return "ASL_L"

        # POINT: only index up
        if f["index"] and not f["thumb"] and not f["middle"] and not f["ring"] and not f["pinky"]:
            return "POINT"

        # THREE: index, middle, ring up; thumb and pinky down
        if not f["thumb"] and f["index"] and f["middle"] and f["ring"] and not f["pinky"]:
            return "THREE"

        # Existing non-ASL mappings (fallbacks)
        # SMILE: map thumbs up to a friendly "SMILE" output
        if f["thumb"] and not f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
            return "SMILE"
        # Keep original thumbs up as a secondary mapping if earlier rules didn't catch
        if f["thumb"] and not f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
            return "THUMBS_UP"
        if f["index"] and f["middle"] and not f["ring"] and not f["pinky"]:
            return "PEACE"
        if f["thumb"] and f["index"] and f["middle"] and f["ring"] and f["pinky"]:
            return "OPEN_PALM"

        # Placeholder for more gestures (e.g., ASL letters)
        return None