import cv2
import mediapipe as mp


class HandDetector:
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.drawer = mp.solutions.drawing_utils
        self.connections = mp.solutions.hands.HAND_CONNECTIONS

    def process(self, frame):
        """Process a BGR frame and return annotated frame and landmarks.

        Returns:
            annotated_frame: frame with landmarks drawn
            hands_data: list of dicts with keys: 'landmarks' (list of (x,y,z)) and 'handedness' ('Left'|'Right')
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        hands_data = []
        if results.multi_hand_landmarks:
            # Handedness may be shorter than landmarks; zip defensively
            handedness_list = getattr(results, "multi_handedness", None)
            for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                self.drawer.draw_landmarks(frame, hand_landmarks, self.connections)
                lm = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
                handed = None
                if handedness_list and i < len(handedness_list):
                    handed = handedness_list[i].classification[0].label
                hands_data.append({"landmarks": lm, "handedness": handed or "Right"})
        return frame, hands_data